"""Étape DVC ``train`` : entraîne et compare les 6 modèles avec MLflow.

Le champion est le modèle qui a la plus petite RMSE sur la validation
(septembre – octobre). La période de test (novembre – décembre, appelée
``prod``) est seulement mesurée, jamais utilisée pour choisir. Le champion est
enregistré dans le Model Registry (alias ``champion``) et dans models/model.joblib.

    python -m steelwatt.models.train
"""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from steelwatt.features.build import TARGET, get_feature_columns
from steelwatt.models.metrics import gain_vs_baseline, regression_metrics
from steelwatt.models.pipelines import MODEL_NAMES, SEQUENCE_MODEL_NAMES, build_model
from steelwatt.models.predict import predict_with_history
from steelwatt.models.pyfunc import log_forecaster
from steelwatt.models.sequence import LSTMForecaster, plot_loss_curve
from steelwatt.models.statistical import ArimaFourierForecaster
from steelwatt.params import load_params

DEFAULT_DATA_DIR = Path("data/processed")
DEFAULT_MODEL = Path("models/model.joblib")
DEFAULT_REPORT = Path("reports/train_metrics.json")
DEFAULT_COMPARISON = Path("reports/model_comparison.md")
DEFAULT_FIGURES = Path("reports/figures")
CHAMPION_ALIAS = "champion"
LOSS_CURVE = "lstm_loss.png"


def set_tracking_uri():
    """Serveur MLflow lu dans MLFLOW_TRACKING_URI, sinon base locale mlflow.db."""
    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    )


def log_sequence_details(model, figures_dir):
    """Journalise ce qui est propre au LSTM (courbe, scalers) et à l'ARIMA (AIC)."""
    if isinstance(model, LSTMForecaster):
        for h in model.history_:
            mlflow.log_metrics(
                {"train_loss": h["train_loss"], "early_stop_loss": h["val_loss"]},
                step=h["epoch"],
            )
        mlflow.log_metric("best_epoch", model.best_epoch_)
        fig = plot_loss_curve(model.history_, model.best_epoch_)
        mlflow.log_figure(fig, LOSS_CURVE)
        if figures_dir is not None:
            Path(figures_dir).mkdir(parents=True, exist_ok=True)
            fig.savefig(Path(figures_dir) / LOSS_CURVE, dpi=110)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scalers.joblib"
            joblib.dump({"x": model.x_scaler_, "y": model.y_scaler_}, path)
            mlflow.log_artifact(str(path), artifact_path="preprocessing")
    if isinstance(model, ArimaFourierForecaster):
        mlflow.log_metric("aic", model.aic_)


def log_model(model, x_example: pd.DataFrame, pred_example: np.ndarray) -> str:
    """Enregistre le modèle comme artefact du run et renvoie son URI."""
    signature = infer_signature(x_example, pred_example)
    if isinstance(model, Pipeline):
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=x_example.head(5),
            serialization_format="cloudpickle",
        )
    else:
        info = log_forecaster(model, signature)
    return info.model_uri


def train_models(
    train: pd.DataFrame,
    val: pd.DataFrame,
    params: dict,
    prod: pd.DataFrame = None,
    figures_dir=None,
    model_names=MODEL_NAMES,
):
    """Entraîne chaque modèle dans un run MLflow.

    Renvoie (nom du champion, champion entraîné, résultats par modèle, URI MLflow
    du champion).
    """
    feat, cfg = params["features"], params["train"]
    numeric, categorical = get_feature_columns(
        feat["lags"], feat["rolling_window"], feat["use_load_type"]
    )
    columns = numeric + categorical
    mape_min = cfg.get("mape_min_kwh", 5.0)
    selection = cfg.get("selection_metric", "rmse")
    # Période à mesurer -> période qui la précède (contexte des modèles de séquence).
    periods = {"val": (val, train)}
    if prod is not None:
        periods["prod"] = (prod, val)

    mlflow.set_experiment(cfg["experiment_name"])
    results, fitted, uris = {}, {}, {}
    for name in model_names:
        kind = "series" if name in SEQUENCE_MODEL_NAMES else "tabular"
        hyper = cfg["models"].get(name, {})
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"model_name": name, "model_type": kind})
            mlflow.log_params({f"model.{k}": v for k, v in hyper.items()})
            mlflow.log_params({f"features.{k}": v for k, v in feat.items()})
            mlflow.log_params({f"split.{k}": v for k, v in params["split"].items()})

            model = build_model(name, numeric, categorical, hyper, cfg["random_state"])
            start = time.perf_counter()
            if kind == "tabular":
                model.fit(train[columns], train[TARGET])
            else:
                model.fit(train)
            fit_seconds = time.perf_counter() - start
            mlflow.log_metric("fit_seconds", fit_seconds)

            entry = {"type": kind, "fit_seconds": round(fit_seconds, 1)}
            for period, (data, history) in periods.items():
                pred = predict_with_history(model, data, history)
                if not np.isfinite(pred).all():
                    raise ValueError(f"{name} : prévisions manquantes sur {period}.")
                entry[period] = regression_metrics(data[TARGET], pred, mape_min)
                mlflow.log_metrics(
                    {f"{period}_{k}": v for k, v in entry[period].items()}
                )
                if period == "val":
                    val_pred = pred
            log_sequence_details(model, figures_dir)
            inputs = model.input_columns if kind == "series" else columns
            uris[name] = log_model(model, val[inputs].head(200), val_pred[:200])
        results[name] = entry
        fitted[name] = model
        m = entry["val"]
        print(
            f"{name:14s} val RMSE={m['rmse']:.3f} MAE={m['mae']:.3f} R2={m['r2']:.3f}"
        )

    if "persistence" in results:
        for period in periods:
            baseline_mae = results["persistence"][period]["mae"]
            for entry in results.values():
                entry[period]["gain_vs_persistence"] = gain_vs_baseline(
                    entry[period]["mae"], baseline_mae
                )
    champion = min(results, key=lambda n: results[n]["val"][selection])
    return champion, fitted[champion], results, uris[champion]


def register_champion(
    model_uri: str, registered_name: str, metrics: dict, champion: str
) -> str:
    """Crée une version dans le Model Registry, lui donne l'alias ``champion``."""
    version = mlflow.register_model(model_uri, registered_name).version
    client = MlflowClient()
    client.set_registered_model_alias(registered_name, CHAMPION_ALIAS, version)
    client.set_model_version_tag(registered_name, version, "model_name", champion)
    for key, value in metrics.items():
        client.set_model_version_tag(
            registered_name, version, f"val_{key}", f"{value:.4f}"
        )
    return str(version)


def comparison_table(results: dict, champion: str) -> str:
    """Tableau Markdown des modèles triés par RMSE de validation."""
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
        for period in ("val", "prod"):
            m = entry.get(period)
            if m is None:
                cells += ["—", "—", "—", "—"]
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


def write_text(path, text: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def train_from_files(
    data_dir=DEFAULT_DATA_DIR,
    model_path=DEFAULT_MODEL,
    report_path=DEFAULT_REPORT,
    params_path="params.yaml",
    comparison_path=DEFAULT_COMPARISON,
    figures_dir=DEFAULT_FIGURES,
) -> dict:
    params = load_params(params_path)
    set_tracking_uri()
    data_dir = Path(data_dir)
    train = pd.read_parquet(data_dir / "train.parquet")
    val = pd.read_parquet(data_dir / "val.parquet")
    prod = pd.read_parquet(data_dir / "prod.parquet")

    champion, model, results, uri = train_models(train, val, params, prod, figures_dir)
    version = register_champion(
        uri,
        params["train"]["registered_model_name"],
        results[champion]["val"],
        champion,
    )
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    report = {
        "champion": champion,
        "selection_metric": f"val_{params['train'].get('selection_metric', 'rmse')}",
        "registry_version": version,
        "models": results,
    }
    write_text(report_path, json.dumps(report, indent=2) + "\n")
    write_text(comparison_path, comparison_table(results, champion))
    print(f"Champion : {champion} (registry v{version}) -> {model_path}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Entraîne et compare les modèles.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
    args = parser.parse_args(argv)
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
