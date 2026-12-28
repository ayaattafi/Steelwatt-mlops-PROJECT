"""Tests du flux de production simulé, de la détection de dérive et du réentraînement."""

from __future__ import annotations

import contextlib
import functools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from steelwatt.api.main import create_app
from steelwatt.api.service import ModelService
from steelwatt.features.build import TARGET, build_features, get_feature_columns
from steelwatt.features.split import split_by_time
from steelwatt.models.pipelines import build_model
from steelwatt.monitoring import flows
from steelwatt.monitoring.drift import (
    categorical_drift,
    drift_report,
    load_batches,
    numeric_drift,
    psi,
)
from steelwatt.monitoring.production import (
    ROWS_PER_DAY,
    run_production_day,
    to_observations,
)
from steelwatt.monitoring.retrain import retrain
from steelwatt.monitoring.simulator import DriftSimulator
from tests.conftest import make_synthetic_df
from tests.test_pipeline import PARAMS

MONITORING = {
    "production_dir": "production",
    "report_dir": "drift",
    "drift_intensity": "none",
    "window_days": 7,
    "psi_threshold": 0.2,
    "p_value": 0.05,
    "drift_share_threshold": 0.30,
    "validation_days": 1,
    "production_cron": "*/15 * * * *",
    "monitoring_cron": "5 * * * *",
}
CHALLENGERS = ("persistence", "xgboost")


@pytest.fixture(scope="module")
def splits() -> dict[str, pd.DataFrame]:
    """40 jours synthétiques découpés en train / val / prod."""
    raw = make_synthetic_df(96 * 40)
    rng = np.random.default_rng(0)
    raw["Usage_kWh"] = 40 + 30 * np.sin(2 * np.pi * raw["NSM"] / 86_400)
    raw["Usage_kWh"] += rng.normal(0, 3, len(raw))
    raw["Lagging_Current_Reactive.Power_kVarh"] = rng.uniform(1, 5, len(raw))
    raw["Lagging_Current_Power_Factor"] = rng.uniform(60, 90, len(raw))
    features = build_features(raw, **PARAMS["features"])
    return split_by_time(features, "2018-01-25", "2018-02-05")


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory, splits: dict) -> Path:
    """Dossier de travail : données, champion Ridge, rapport et params.yaml."""
    root = tmp_path_factory.mktemp("workspace")
    (root / "data").mkdir()
    for name, part in splits.items():
        part.to_parquet(root / "data" / f"{name}.parquet", index=False)
    params = {**PARAMS, "monitoring": MONITORING}
    (root / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    feat = PARAMS["features"]
    numeric, categorical = get_feature_columns(
        feat["lags"], feat["rolling_window"], feat["use_load_type"]
    )
    model = build_model("ridge", numeric, categorical, {"alpha": 1.0}, 0)
    model.fit(splits["train"][numeric + categorical], splits["train"][TARGET])
    (root / "models").mkdir()
    joblib.dump(model, root / "models" / "model.joblib")
    report = {"champion": "ridge", "registry_version": "1", "models": {"ridge": {}}}
    (root / "reports").mkdir()
    (root / "reports" / "train_metrics.json").write_text(json.dumps(report))
    return root


@pytest.fixture(scope="module")
def client(workspace: Path) -> TestClient:
    svc = ModelService.from_files(
        workspace / "models" / "model.joblib",
        workspace / "reports" / "train_metrics.json",
        workspace / "params.yaml",
    )
    with TestClient(create_app(svc)) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def production_dir(workspace: Path, client: TestClient) -> Path:
    """Deux jours produits : le premier sans dérive, le second en dérive critique."""
    directory = workspace / "production"
    run_production_day(workspace / "data", directory, client, "none")
    run_production_day(workspace / "data", directory, client, "critical")
    return directory


def test_simulator_shifts_only_targeted_columns(splits: dict) -> None:
    """La dérive augmente la charge et la puissance réactive, baisse le facteur."""
    frame = splits["prod"].head(10)
    out = DriftSimulator("moderate").apply(frame)
    assert np.allclose(out["Usage_kWh"], frame["Usage_kWh"] * 1.25)
    assert np.allclose(out["lag_96"], frame["lag_96"] * 1.25)
    assert np.allclose(out[TARGET], frame[TARGET] * 1.25)
    pf = "Lagging_Current_Power_Factor"
    assert (out[pf] < frame[pf]).all()
    assert out["NSM"].equals(frame["NSM"])
    assert DriftSimulator("none").apply(frame).equals(frame)
    with pytest.raises(ValueError, match="Intensité"):
        DriftSimulator("extreme")


def test_psi_and_tests_detect_a_shift() -> None:
    """PSI nul sur la même distribution, élevé après un décalage ; KS et χ² idem."""
    rng = np.random.default_rng(0)
    reference = pd.Series(rng.normal(0, 1, 5_000))
    same = pd.Series(rng.normal(0, 1, 500))
    shifted = pd.Series(rng.normal(1.5, 1, 500))
    assert psi(reference, reference) == pytest.approx(0.0)
    assert psi(reference, shifted) > 0.5
    assert not numeric_drift(reference, same, 0.2, 0.05)["drifted"]
    assert numeric_drift(reference, shifted, 0.2, 0.05)["drifted"]
    assert psi(pd.Series([1.0] * 100), pd.Series([2.0] * 10)) == 0.0

    cats = pd.Series(rng.choice(["a", "b"], 2_000, p=[0.5, 0.5]))
    assert not categorical_drift(cats, cats.head(300), 0.05)["drifted"]
    skewed = pd.Series(rng.choice(["a", "b"], 300, p=[0.9, 0.1]))
    assert categorical_drift(cats, skewed, 0.05)["drifted"]


def test_production_day_archives_batch_with_predictions(
    production_dir: Path, splits: dict
) -> None:
    """Chaque appel traite le jour suivant et archive 96 lignes avec leurs prévisions."""
    first, second = sorted(production_dir.glob("*.parquet"))
    batch = pd.read_parquet(first)
    assert len(batch) == ROWS_PER_DAY
    assert batch["timestamp"].equals(splits["prod"]["timestamp"].head(ROWS_PER_DAY))
    assert np.isfinite(batch["prediction"]).all()
    drifted = pd.read_parquet(second)
    expected = splits["prod"]["Usage_kWh"].iloc[ROWS_PER_DAY : 2 * ROWS_PER_DAY]
    assert np.allclose(drifted["Usage_kWh"], expected * 1.5)
    assert len(load_batches(production_dir, 7)) == 2 * ROWS_PER_DAY
    assert len(to_observations(batch.head(3))) == 3


def test_production_stops_when_period_is_exhausted(
    workspace: Path, client: TestClient, tmp_path: Path
) -> None:
    """Une fois tous les jours traités, le flux refuse de continuer."""
    directory = tmp_path / "production"
    directory.mkdir()
    for i in range(50):
        (directory / f"{i:03d}.parquet").touch()
    with pytest.raises(ValueError, match="épuisée"):
        run_production_day(workspace / "data", directory, client)
    with pytest.raises(FileNotFoundError):
        load_batches(tmp_path / "vide", 7)


def test_drift_report_flags_injected_drift(production_dir: Path, splits: dict) -> None:
    """Jour sans dérive : part faible ; jour en dérive critique : part ≥ 30 %."""
    first, second = sorted(production_dir.glob("*.parquet"))
    train = splits["train"]
    calm = drift_report(train, pd.read_parquet(first), PARAMS["features"], 0.2, 0.05)
    critical = drift_report(
        train, pd.read_parquet(second), PARAMS["features"], 0.2, 0.05
    )
    expected = set(train.columns) - {"timestamp", "target_timestamp", TARGET}
    assert set(calm["features"]) == expected
    assert "mae" in calm and calm["persistence_mae"] > 0
    assert calm["drift_share"] < 0.30 <= critical["drift_share"]
    assert "Lagging_Current_Power_Factor" in critical["drifted_features"]


def test_retrain_compares_challenger_to_champion(
    workspace: Path, production_dir: Path, splits: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Le challenger est évalué sur le dernier jour ; s'il gagne, il remplace le champion."""
    monkeypatch.chdir(workspace)
    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(workspace / 'mlflow.db').as_posix()}"
    )
    model_path, report_path = workspace / "m.joblib", workspace / "r.json"
    joblib.dump(joblib.load(workspace / "models" / "model.joblib"), model_path)
    params = yaml.safe_load((workspace / "params.yaml").read_text(encoding="utf-8"))
    outcome = retrain(
        splits["train"],
        splits["val"],
        load_batches(production_dir, 7),
        params,
        model_path,
        report_path,
        validation_days=1,
        model_names=CHALLENGERS,
    )
    assert outcome["n_val"] == ROWS_PER_DAY
    assert outcome["n_train"] == len(splits["train"]) + len(splits["val"]) + ROWS_PER_DAY
    assert outcome["challenger"] in CHALLENGERS
    assert outcome["promoted"] == (outcome["challenger_mae"] < outcome["champion_mae"])
    if outcome["promoted"]:
        assert outcome["registry_version"] is not None
        assert json.loads(report_path.read_text())["champion"] == outcome["challenger"]
    else:
        assert not report_path.exists()


def test_flows_end_to_end(
    workspace: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Production → monitoring → réentraînement avec Prefect, sans réseau."""
    from prefect.testing.utilities import prefect_test_harness

    monkeypatch.chdir(workspace)
    monkeypatch.setattr(flows, "DATA_DIR", workspace / "data")
    monkeypatch.setattr(flows, "MODEL_PATH", workspace / "models" / "model.joblib")
    monkeypatch.setattr(flows, "REPORT_PATH", workspace / "reports" / "train_metrics.json")
    monkeypatch.setattr(flows.httpx, "Client", lambda **_: contextlib.nullcontext(client))
    monkeypatch.setattr(flows, "retrain", functools.partial(retrain, model_names=CHALLENGERS))
    monkeypatch.setenv("PUSHGATEWAY_URL", "http://127.0.0.1:9")
    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(workspace / 'mlflow.db').as_posix()}"
    )
    params = yaml.safe_load((workspace / "params.yaml").read_text(encoding="utf-8"))
    params["monitoring"]["production_dir"] = "production_flow"
    (workspace / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")

    with prefect_test_harness():
        assert len(flows.production_flow("critical", days=3)) == 3
        report = flows.monitoring_flow()
    assert (workspace / "drift" / "drift.json").exists()
    assert (workspace / "drift" / "evidently.html").stat().st_size > 0
    assert report["drift_share"] >= 0.30
    assert report["retraining"]["challenger"] in CHALLENGERS
    assert (workspace / "drift" / "retrain.json").exists()


def test_cli_dispatches_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chaque sous-commande appelle le flow correspondant."""
    calls: list[tuple] = []
    monkeypatch.setattr(flows, "production_flow", lambda *a: calls.append(("p", a)))
    monkeypatch.setattr(flows, "monitoring_flow", lambda *a: calls.append(("m", a)))
    monkeypatch.setattr(flows, "retraining_flow", lambda *a: calls.append(("r", a)))
    flows.main(["production", "--intensity", "low", "--days", "3"])
    flows.main(["monitoring", "--deploy"])
    flows.main(["retrain"])
    assert calls == [("p", ("low", 3)), ("m", (True,)), ("r", (False,))]
