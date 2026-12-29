"""Flows Prefect : flux de production simulé, monitoring de dérive, réentraînement.

Usage ::

    python -m steelwatt.monitoring.flows production [--intensity critical] [--days 7]
    python -m steelwatt.monitoring.flows monitoring [--deploy]
    python -m steelwatt.monitoring.flows retrain [--deploy]
    python -m steelwatt.monitoring.flows serve [--deploy]
"""

import argparse
import json
import logging
import os
import subprocess
from pathlib import Path

import httpx
import pandas as pd
from prefect import flow, serve, task
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from steelwatt.monitoring.drift import drift_report, load_batches, save_evidently_report
from steelwatt.monitoring.production import run_production_day
from steelwatt.monitoring.retrain import retrain
from steelwatt.monitoring.simulator import INTENSITIES
from steelwatt.params import load_params

logger = logging.getLogger(__name__)

DATA_DIR = Path("data/processed")
MODEL_PATH = Path("models/model.joblib")
REPORT_PATH = Path("reports/train_metrics.json")
SWITCH_SCRIPT = Path("deploy/switch.sh")
PUSH_JOB = "steelwatt-monitoring"


def api_url() -> str:
    return os.environ.get("API_URL", "http://localhost:8000")


def pushgateway_url() -> str:
    return os.environ.get("PUSHGATEWAY_URL", "http://localhost:9091")


def api_client() -> httpx.Client:
    return httpx.Client(base_url=api_url(), timeout=60)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@task(retries=2, retry_delay_seconds=15)
def produce_day(cfg: dict, intensity: str) -> str:
    """Envoie un jour de mesures à l'API et archive le lot."""
    with api_client() as client:
        path = run_production_day(
            DATA_DIR, Path(cfg["production_dir"]), client, intensity
        )
    return str(path)


@task
def analyse(cfg: dict, params: dict) -> dict:
    """Compare la fenêtre récente à la période d'entraînement."""
    reference = pd.read_parquet(DATA_DIR / "train.parquet")
    current = load_batches(Path(cfg["production_dir"]), cfg["window_days"])
    report = drift_report(
        reference, current, params["features"], cfg["psi_threshold"], cfg["p_value"]
    )
    report_dir = Path(cfg["report_dir"])
    columns = list(report["features"])
    save_evidently_report(reference, current, columns, report_dir / "evidently.html")
    write_json(report_dir / "drift.json", report)
    return report


@task
def publish(report: dict, retraining: bool) -> None:
    """Pousse les métriques de dérive vers la Pushgateway Prometheus."""
    registry = CollectorRegistry()
    drift_share = Gauge(
        "steelwatt_drift_share", "Part des features en dérive.", registry=registry
    )
    rolling_mae = Gauge(
        "steelwatt_rolling_mae_kwh", "MAE sur la fenêtre récente.", registry=registry
    )
    triggered = Gauge(
        "steelwatt_retraining_triggered",
        "1 si un réentraînement est lancé.",
        registry=registry,
    )
    feature_psi = Gauge(
        "steelwatt_feature_psi", "PSI par feature.", ["feature"], registry=registry
    )
    drift_share.set(report["drift_share"])
    rolling_mae.set(report.get("mae", float("nan")))
    triggered.set(int(retraining))
    for name, result in report["features"].items():
        if "psi" in result:
            feature_psi.labels(name).set(result["psi"])
    try:
        push_to_gateway(pushgateway_url(), job=PUSH_JOB, registry=registry)
    except OSError as exc:
        logger.warning("Pushgateway injoignable (%s) : métriques non publiées.", exc)


@task
def train_challengers(cfg: dict, params: dict) -> dict:
    """Entraîne les challengers et promeut le meilleur s'il bat le champion."""
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    val = pd.read_parquet(DATA_DIR / "val.parquet")
    recent = load_batches(Path(cfg["production_dir"]), cfg["window_days"])
    return retrain(
        train, val, recent, params, MODEL_PATH, REPORT_PATH, cfg["validation_days"]
    )


@task
def switch_traffic() -> None:
    """Déploie le nouveau champion sur la couleur inactive puis bascule Nginx."""
    subprocess.run(["sh", str(SWITCH_SCRIPT)], check=True)


@flow(name="steelwatt-production")
def production_flow(intensity: str | None = None, days: int = 1) -> list:
    cfg = load_params()["monitoring"]
    if intensity is None:
        intensity = cfg["drift_intensity"]
    paths = []
    for _ in range(days):
        paths.append(produce_day(cfg, intensity))
    return paths


@flow(name="steelwatt-retraining")
def retraining_flow(deploy: bool = False) -> dict:
    params = load_params()
    cfg = params["monitoring"]
    outcome = train_challengers(cfg, params)
    write_json(Path(cfg["report_dir"]) / "retrain.json", outcome)
    if outcome["promoted"] and deploy:
        switch_traffic()
    return outcome


@flow(name="steelwatt-monitoring")
def monitoring_flow(deploy: bool = False) -> dict:
    params = load_params()
    cfg = params["monitoring"]
    report = analyse(cfg, params)
    retraining = report["drift_share"] >= cfg["drift_share_threshold"]
    publish(report, retraining)
    if retraining:
        report["retraining"] = retraining_flow(deploy)
    return report


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    production = sub.add_parser("production")
    production.add_argument("--intensity", choices=INTENSITIES)
    production.add_argument("--days", type=int, default=1)
    for name in ("monitoring", "retrain", "serve"):
        sub.add_parser(name).add_argument("--deploy", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    if args.command == "production":
        production_flow(args.intensity, args.days)
    elif args.command == "monitoring":
        monitoring_flow(args.deploy)
    elif args.command == "retrain":
        retraining_flow(args.deploy)
    else:
        cfg = load_params()["monitoring"]
        serve(
            production_flow.to_deployment("production", cron=cfg["production_cron"]),
            monitoring_flow.to_deployment(
                "monitoring",
                cron=cfg["monitoring_cron"],
                parameters={"deploy": args.deploy},
            ),
        )


if __name__ == "__main__":
    main()
