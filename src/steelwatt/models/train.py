"""Entraînement et comparaison des modèles avec MLflow (étape DVC ``train``).

Les 4 modèles (persistance, Ridge, Random Forest, XGBoost) sont entraînés sur
janvier – août et comparés sur la validation (septembre – octobre). Chaque
modèle fait l'objet d'un run MLflow ; le meilleur en MAE de validation est
enregistré dans le Model Registry avec l'alias ``champion`` et sauvegardé dans
``models/model.joblib`` (sortie DVC).

Le serveur de tracking est lu dans ``MLFLOW_TRACKING_URI`` (par exemple
``http://127.0.0.1:5000``) ; à défaut, une base locale ``mlflow.db`` est utilisée.

Usage ::

    python -m steelwatt.models.train [--data-dir ...] [--model ...] [--report ...]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
import skops.io as skops_io
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from steelwatt.features.build import TARGET, get_feature_columns
from steelwatt.models.metrics import gain_vs_baseline, regression_metrics
from steelwatt.models.pipelines import MODEL_NAMES, build_model
from steelwatt.params import DEFAULT_PARAMS, load_params

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR: Path = Path("data/processed")
DEFAULT_MODEL: Path = Path("models/model.joblib")
DEFAULT_REPORT: Path = Path("reports/train_metrics.json")
DEFAULT_TRACKING_URI: str = "sqlite:///mlflow.db"
CHAMPION_ALIAS: str = "champion"
TRUSTED_PREFIXES: tuple[str, ...] = ("steelwatt.", "sklearn.", "xgboost.")


def _git_commit() -> str:
    """Renvoie le commit Git courant, pour relier chaque run au code.

    Returns:
        Le hash court du commit, ou ``unknown`` hors d'un dépôt Git.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _trusted_types(pipe: Pipeline) -> list[str]:
    """Liste les types à autoriser pour la sérialisation skops de MLflow.

    Seuls nos propres types et ceux de scikit-learn et XGBoost sont acceptés ;
    tout autre type
    inconnu fait échouer l'entraînement plutôt que d'être approuvé en silence.

    Args:
        pipe: Pipeline entraîné à sérialiser.

    Returns:
        Les noms de types à passer à ``skops_trusted_types``.

    Raises:
        TypeError: Si un type inattendu figure dans le pipeline.
    """
    untrusted = skops_io.get_untrusted_types(data=skops_io.dumps(pipe))
    unexpected = [t for t in untrusted if not t.startswith(TRUSTED_PREFIXES)]
    if unexpected:
        raise TypeError(f"Types non autorisés dans le modèle : {unexpected}")
    return untrusted


def _log_params(params: dict[str, Any], model_name: str) -> None:
    """Journalise dans MLflow les paramètres utiles à la reproduction d'un run.

    Args:
        params: Contenu complet de ``params.yaml``.
        model_name: Modèle du run.
    """
    hyper = params["train"]["models"].get(model_name, {})
    mlflow.log_params({f"model.{k}": v for k, v in hyper.items()})
    mlflow.log_params({f"features.{k}": v for k, v in params["features"].items()})
    mlflow.log_params({f"split.{k}": v for k, v in params["split"].items()})


def train_models(
    train: pd.DataFrame,
    val: pd.DataFrame,
    params: dict[str, Any],
    log_models: bool = True,
) -> tuple[str, Pipeline, dict[str, dict[str, float]], str | None]:
    """Entraîne et compare les modèles, chacun dans un run MLflow.

    Args:
        train: Jeu d'entraînement (features + cible).
        val: Jeu de validation.
        params: Contenu complet de ``params.yaml``.
        log_models: Enregistrer les modèles comme artefacts MLflow.

    Returns:
        Le nom du champion, son pipeline entraîné, les métriques de validation
        de chaque modèle et l'URI MLflow du champion (``None`` sans artefact).
    """
    feat = params["features"]
    numeric, categorical = get_feature_columns(
        feat["lags"], feat["rolling_window"], feat["use_load_type"]
    )
    columns = numeric + categorical
    x_train, y_train = train[columns], train[TARGET]
    x_val, y_val = val[columns], val[TARGET]

    mlflow.set_experiment(params["train"]["experiment_name"])
    results: dict[str, dict[str, float]] = {}
    fitted: dict[str, Pipeline] = {}
    model_uris: dict[str, str | None] = {}
    commit = _git_commit()
    for name in MODEL_NAMES:
        hyper = params["train"]["models"].get(name, {})
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"model_name": name, "git_commit": commit})
            _log_params(params, name)
            pipe = build_model(
                name, numeric, categorical, hyper, params["train"]["random_state"]
            )
            pipe.fit(x_train, y_train)
            pred = pipe.predict(x_val)
            metrics = regression_metrics(y_val, pred)
            mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
            model_uris[name] = None
            if log_models:
                info = mlflow.sklearn.log_model(
                    sk_model=pipe,
                    name="model",
                    signature=infer_signature(x_val.head(100), pred[:100]),
                    input_example=x_val.head(5),
                    skops_trusted_types=_trusted_types(pipe),
                )
                model_uris[name] = info.model_uri
        results[name] = metrics
        fitted[name] = pipe
        logger.info(
            "%-14s MAE=%.3f RMSE=%.3f R2=%.3f",
            name,
            metrics["mae"],
            metrics["rmse"],
            metrics["r2"],
        )

    baseline_mae = results["persistence"]["mae"]
    for metrics in results.values():
        metrics["gain_vs_persistence"] = gain_vs_baseline(metrics["mae"], baseline_mae)
    champion = min(results, key=lambda n: results[n]["mae"])
    return champion, fitted[champion], results, model_uris[champion]


def register_champion(
    model_uri: str, model_name: str, metrics: dict[str, float]
) -> str:
    """Enregistre le champion dans le Model Registry et lui donne l'alias.

    Args:
        model_uri: URI MLflow du modèle à enregistrer.
        model_name: Nom du modèle dans le registry.
        metrics: Métriques de validation à attacher à la version.

    Returns:
        Le numéro de version enregistré.
    """
    version = mlflow.register_model(model_uri, model_name).version
    client = MlflowClient()
    client.set_registered_model_alias(model_name, CHAMPION_ALIAS, version)
    for key, value in metrics.items():
        client.set_model_version_tag(model_name, version, f"val_{key}", f"{value:.4f}")
    return str(version)


def train_from_files(
    data_dir: Path = DEFAULT_DATA_DIR,
    model_path: Path = DEFAULT_MODEL,
    report_path: Path = DEFAULT_REPORT,
    params_path: Path = DEFAULT_PARAMS,
) -> dict[str, Any]:
    """Lit train/val, entraîne les modèles, enregistre le champion et le rapport.

    Args:
        data_dir: Dossier contenant ``train.parquet`` et ``val.parquet``.
        model_path: Chemin de sauvegarde du champion (joblib).
        report_path: Rapport JSON de comparaison des modèles.
        params_path: Fichier ``params.yaml``.

    Returns:
        Le rapport de comparaison.
    """
    params = load_params(params_path)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    train = pd.read_parquet(Path(data_dir) / "train.parquet")
    val = pd.read_parquet(Path(data_dir) / "val.parquet")

    champion, pipe, results, uri = train_models(train, val, params)
    version = None
    if uri is not None:
        version = register_champion(
            uri, params["train"]["registered_model_name"], results[champion]
        )

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)
    report = {
        "champion": champion,
        "registry_version": version,
        "models": results,
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    logger.info("Champion : %s (registry v%s) -> %s", champion, version, model_path)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Analyse les arguments de la ligne de commande.

    Args:
        argv: Liste d'arguments (``None`` = ``sys.argv``).

    Returns:
        Les arguments analysés.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée CLI de l'étape ``train``.

    Args:
        argv: Liste d'arguments (``None`` = ``sys.argv``).
    """
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s"
    )
    args = parse_args(argv)
    train_from_files(args.data_dir, args.model, args.report, args.params)


if __name__ == "__main__":
    main()
