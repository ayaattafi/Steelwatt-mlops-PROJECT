"""Entraînement et comparaison des modèles avec MLflow (étape DVC ``train``).

Six modèles sont entraînés sur janvier – août :

* tabulaires : persistance naïve (t + 1 h = t), Ridge, Random Forest, XGBoost ;
* séries temporelles : ARIMA avec saisonnalités de Fourier, LSTM (PyTorch).

Chaque modèle fait l'objet d'un run MLflow. Le **champion** est celui qui a la
plus petite RMSE de **validation** (septembre – octobre) ; il est enregistré
dans le Model Registry avec l'alias ``champion`` et sauvegardé dans
``models/model.joblib``. Les scores sur la période de test (novembre –
décembre, appelée ``prod``) sont mesurés pour tous les modèles et rapportés,
mais n'interviennent **pas** dans le choix : sinon le test ne serait plus une
mesure honnête sur des données jamais vues.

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
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import skops.io as skops_io
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from steelwatt.features.build import TARGET, get_feature_columns
from steelwatt.models.context import predict_split
from steelwatt.models.metrics import (
    DEFAULT_MAPE_MIN,
    gain_vs_baseline,
    regression_metrics,
)
from steelwatt.models.pipelines import MODEL_NAMES, SEQUENCE_MODEL_NAMES, build_model
from steelwatt.models.pyfunc import log_forecaster
from steelwatt.models.sequence import LSTMForecaster, plot_loss_curve
from steelwatt.models.statistical import ArimaFourierForecaster
from steelwatt.params import DEFAULT_PARAMS, load_params

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR: Path = Path("data/processed")
DEFAULT_MODEL: Path = Path("models/model.joblib")
DEFAULT_REPORT: Path = Path("reports/train_metrics.json")
DEFAULT_COMPARISON: Path = Path("reports/model_comparison.md")
DEFAULT_FIGURES: Path = Path("reports/figures")
DEFAULT_TRACKING_URI: str = "sqlite:///mlflow.db"
CHAMPION_ALIAS: str = "champion"
TRUSTED_PREFIXES: tuple[str, ...] = ("steelwatt.", "sklearn.", "xgboost.")
LOSS_CURVE: str = "lstm_loss.png"
SPLITS: tuple[str, ...] = ("val", "prod")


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
    tout autre type inconnu fait échouer l'entraînement plutôt que d'être
    approuvé en silence.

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


def _log_sequence_details(model: Any, figures_dir: Path | None) -> None:
    """Journalise les détails propres aux modèles de séries temporelles.

    LSTM : pertes par époque, courbe d'apprentissage et normalisations
    (scalers). ARIMA : critère AIC et coefficients estimés.

    Args:
        model: Modèle entraîné.
        figures_dir: Dossier où copier la courbe d'apprentissage (optionnel).
    """
    if isinstance(model, LSTMForecaster):
        for h in model.history_:
            mlflow.log_metrics(
                {"train_loss": h["train_loss"], "early_stop_loss": h["val_loss"]},
                step=int(h["epoch"]),
            )
        mlflow.log_metrics(
            {"best_epoch": model.best_epoch_, "epochs_run": len(model.history_)}
        )
        fig = plot_loss_curve(model.history_, model.best_epoch_)
        mlflow.log_figure(fig, LOSS_CURVE)
        if figures_dir is not None:
            Path(figures_dir).mkdir(parents=True, exist_ok=True)
            fig.savefig(Path(figures_dir) / LOSS_CURVE, dpi=110)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scalers.joblib"
            joblib.dump({"x": model.x_scaler_, "y": model.y_scaler_}, path)
            mlflow.log_artifact(str(path), artifact_path="preprocessing")
    elif isinstance(model, ArimaFourierForecaster):
        mlflow.log_metric("aic", model.aic_)
        mlflow.log_dict({"params": model.params_.tolist()}, "arima_params.json")


def _log_model(
    model: Any, x_example: pd.DataFrame, pred_example: np.ndarray
) -> str | None:
    """Journalise le modèle dans MLflow (scikit-learn ou pyfunc).

    Args:
        model: Modèle entraîné.
        x_example: Exemple d'entrée (pour la signature).
        pred_example: Prévisions correspondantes.

    Returns:
        L'URI du modèle journalisé.
    """
    signature = infer_signature(x_example, pred_example)
    if isinstance(model, Pipeline):
        info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=x_example.head(5),
            skops_trusted_types=_trusted_types(model),
        )
    else:
        info = log_forecaster(model, signature)
    return info.model_uri


def _fit(model: Any, train: pd.DataFrame, columns: list[str]) -> Any:
    """Entraîne un modèle selon son type.

    Args:
        model: Modèle non entraîné.
        train: Lignes d'entraînement complètes.
        columns: Features des modèles tabulaires.

    Returns:
        Le modèle entraîné.
    """
    if isinstance(model, Pipeline):
        return model.fit(train[columns], train[TARGET])
    return model.fit(train)


def train_models(
    train: pd.DataFrame,
    val: pd.DataFrame,
    params: dict[str, Any],
    prod: pd.DataFrame | None = None,
    log_models: bool = True,
    figures_dir: Path | None = None,
    model_names: tuple[str, ...] = MODEL_NAMES,
) -> tuple[str, Any, dict[str, dict[str, Any]], str | None]:
    """Entraîne et compare les modèles, chacun dans un run MLflow.

    Args:
        train: Jeu d'entraînement (features + cible).
        val: Jeu de validation, qui sert à choisir le champion.
        params: Contenu complet de ``params.yaml``.
        prod: Période de test (rapportée, jamais utilisée pour choisir).
        log_models: Enregistrer les modèles comme artefacts MLflow.
        figures_dir: Dossier de la courbe d'apprentissage du LSTM.
        model_names: Modèles à comparer.

    Returns:
        Le nom du champion, le modèle entraîné, les résultats de chaque modèle
        (métriques ``val`` et ``prod``, durée d'entraînement) et l'URI MLflow
        du champion (``None`` sans artefact).
    """
    feat, cfg = params["features"], params["train"]
    numeric, categorical = get_feature_columns(
        feat["lags"], feat["rolling_window"], feat["use_load_type"]
    )
    columns = numeric + categorical
    mape_min = cfg.get("mape_min_kwh", DEFAULT_MAPE_MIN)
    selection = cfg.get("selection_metric", "rmse")
    periods = {"val": (val, train)}
    if prod is not None:
        periods["prod"] = (prod, val)  # contexte du test = fin de la validation

    mlflow.set_experiment(cfg["experiment_name"])
    results: dict[str, dict[str, Any]] = {}
    fitted: dict[str, Any] = {}
    model_uris: dict[str, str | None] = {}
    commit = _git_commit()
    for name in model_names:
        kind = "series" if name in SEQUENCE_MODEL_NAMES else "tabular"
        hyper = cfg["models"].get(name, {})
        with mlflow.start_run(run_name=name):
            mlflow.set_tags(
                {"model_name": name, "model_type": kind, "git_commit": commit}
            )
            _log_params(params, name)
            model = build_model(name, numeric, categorical, hyper, cfg["random_state"])
            start = time.perf_counter()
            _fit(model, train, columns)
            fit_seconds = time.perf_counter() - start
            entry: dict[str, Any] = {"type": kind, "fit_seconds": round(fit_seconds, 1)}
            for period, (data, history) in periods.items():
                pred = predict_split(model, data, history)
                if not np.isfinite(pred).all():
                    raise ValueError(f"{name} : prévisions manquantes sur {period}.")
                metrics = regression_metrics(data[TARGET], pred, mape_min)
                mlflow.log_metrics({f"{period}_{k}": v for k, v in metrics.items()})
                entry[period] = metrics
                if period == "val":
                    val_pred = pred
            mlflow.log_metric("fit_seconds", fit_seconds)
            _log_sequence_details(model, figures_dir)
            model_uris[name] = None
            if log_models:
                inputs = getattr(model, "input_columns", columns)
                model_uris[name] = _log_model(
                    model, val[inputs].head(200), val_pred[:200]
                )
        results[name] = entry
        fitted[name] = model
        logger.info(
            "%-14s val RMSE=%.3f MAE=%.3f R2=%.3f MAPE=%.1f%% (%.0f s)",
            name,
            entry["val"]["rmse"],
            entry["val"]["mae"],
            entry["val"]["r2"],
            entry["val"]["mape"],
            fit_seconds,
        )

    if "persistence" in results:
        for period in periods:
            baseline_mae = results["persistence"][period]["mae"]
            for entry in results.values():
                entry[period]["gain_vs_persistence"] = gain_vs_baseline(
                    entry[period]["mae"], baseline_mae
                )
    # Choix sur la validation uniquement.
    champion = min(results, key=lambda n: results[n]["val"][selection])
    return champion, fitted[champion], results, model_uris[champion]


def register_champion(
    model_uri: str, model_name: str, metrics: dict[str, float], champion: str
) -> str:
    """Enregistre le champion dans le Model Registry et lui donne l'alias.

    Args:
        model_uri: URI MLflow du modèle à enregistrer.
        model_name: Nom du modèle dans le registry.
        metrics: Métriques de validation à attacher à la version.
        champion: Nom du modèle retenu (ex. ``xgboost``).

    Returns:
        Le numéro de version enregistré.
    """
    version = mlflow.register_model(model_uri, model_name).version
    client = MlflowClient()
    client.set_registered_model_alias(model_name, CHAMPION_ALIAS, version)
    client.set_model_version_tag(model_name, version, "model_name", champion)
    for key, value in metrics.items():
        client.set_model_version_tag(model_name, version, f"val_{key}", f"{value:.4f}")
    return str(version)


def comparison_table(results: dict[str, dict[str, Any]], champion: str) -> str:
    """Construit le tableau comparatif Markdown de tous les modèles.

    Args:
        results: Résultats renvoyés par :func:`train_models`.
        champion: Modèle retenu.

    Returns:
        Le tableau, trié par RMSE de validation croissante.
    """
    lines = [
        "# Comparaison des modèles — prévision à t + 1 h",
        "",
        "Champion choisi sur la **RMSE de validation** (septembre – octobre). "
        "Le test (novembre – décembre) n'a servi qu'à mesurer, jamais à choisir. "
        "MAPE calculée sur les intervalles de plus de 5 kWh.",
        "",
        "| Modèle | Type | Val RMSE | Val MAE | Val R² | Val MAPE | "
        "Test RMSE | Test MAE | Test R² | Test MAPE | Entraînement |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    kinds = {"tabular": "tabulaire", "series": "série temporelle"}
    for name in sorted(results, key=lambda n: results[n]["val"]["rmse"]):
        entry = results[name]
        label = f"**{name}** (champion)" if name == champion else name
        cells = [label, kinds[entry["type"]]]
        for period in SPLITS:
            m = entry.get(period)
            if m is None:
                cells += ["—"] * 4
            else:
                cells += [
                    f"{m['rmse']:.2f}",
                    f"{m['mae']:.2f}",
                    f"{m['r2']:.3f}",
                    f"{m['mape']:.1f} %",
                ]
        cells.append(f"{entry['fit_seconds']:.0f} s")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _write_text(path: Path, text: str) -> None:
    """Écrit un fichier texte UTF-8 avec des fins de ligne LF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def train_from_files(
    data_dir: Path = DEFAULT_DATA_DIR,
    model_path: Path = DEFAULT_MODEL,
    report_path: Path = DEFAULT_REPORT,
    params_path: Path = DEFAULT_PARAMS,
    comparison_path: Path = DEFAULT_COMPARISON,
    figures_dir: Path = DEFAULT_FIGURES,
) -> dict[str, Any]:
    """Lit les jeux, entraîne les modèles, enregistre le champion et les rapports.

    Args:
        data_dir: Dossier contenant ``train``, ``val`` et ``prod.parquet``.
        model_path: Chemin de sauvegarde du champion (joblib).
        report_path: Rapport JSON de comparaison des modèles.
        params_path: Fichier ``params.yaml``.
        comparison_path: Tableau comparatif Markdown.
        figures_dir: Dossier de la courbe d'apprentissage du LSTM.

    Returns:
        Le rapport de comparaison.
    """
    params = load_params(params_path)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    data_dir = Path(data_dir)
    train = pd.read_parquet(data_dir / "train.parquet")
    val = pd.read_parquet(data_dir / "val.parquet")
    prod = pd.read_parquet(data_dir / "prod.parquet")

    champion, model, results, uri = train_models(
        train, val, params, prod=prod, figures_dir=figures_dir
    )
    version = None
    if uri is not None:
        version = register_champion(
            uri,
            params["train"]["registered_model_name"],
            results[champion]["val"],
            champion,
        )

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    report = {
        "champion": champion,
        "selection_metric": f"val_{params['train'].get('selection_metric', 'rmse')}",
        "registry_version": version,
        "models": results,
    }
    _write_text(report_path, json.dumps(report, indent=2) + "\n")
    _write_text(comparison_path, comparison_table(results, champion))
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
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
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
    train_from_files(
        args.data_dir,
        args.model,
        args.report,
        args.params,
        args.comparison,
        args.figures_dir,
    )


if __name__ == "__main__":
    main()
