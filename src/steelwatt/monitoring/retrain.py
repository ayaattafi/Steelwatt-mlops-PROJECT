"""Réentraînement : challengers sur les données récentes, promotion si meilleure MAE."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd

from steelwatt.features.build import TARGET
from steelwatt.models.context import predict_split
from steelwatt.models.metrics import regression_metrics
from steelwatt.models.pipelines import MODEL_NAMES
from steelwatt.models.train import (
    DEFAULT_TRACKING_URI,
    register_champion,
    train_models,
)
from steelwatt.monitoring.drift import PREDICTION
from steelwatt.monitoring.production import ROWS_PER_DAY


def retrain(
    train: pd.DataFrame,
    val: pd.DataFrame,
    recent: pd.DataFrame,
    params: dict[str, Any],
    model_path: Path,
    report_path: Path,
    validation_days: int,
    model_names: tuple[str, ...] = MODEL_NAMES,
) -> dict[str, Any]:
    """Compare le champion servi aux challengers réentraînés avec le passé récent."""
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    recent = recent.drop(columns=PREDICTION, errors="ignore")
    cut = max(len(recent) - validation_days * ROWS_PER_DAY, 0)
    new_train = pd.concat([train, val, recent.iloc[:cut]], ignore_index=True)
    new_val = recent.iloc[cut:].reset_index(drop=True)

    champion = joblib.load(model_path)
    champion_pred = predict_split(champion, new_val, new_train)
    champion_mae = regression_metrics(new_val[TARGET], champion_pred)["mae"]
    name, model, results, uri = train_models(
        new_train, new_val, params, model_names=model_names
    )
    challenger_mae = results[name]["val"]["mae"]
    outcome: dict[str, Any] = {
        "champion_mae": champion_mae,
        "challenger": name,
        "challenger_mae": challenger_mae,
        "promoted": bool(challenger_mae < champion_mae),
        "registry_version": None,
        "n_train": int(len(new_train)),
        "n_val": int(len(new_val)),
    }
    if outcome["promoted"]:
        cfg = params["train"]
        outcome["registry_version"] = register_champion(
            uri, cfg["registered_model_name"], results[name]["val"], name
        )
        joblib.dump(model, model_path)
        report = {
            "champion": name,
            "selection_metric": f"val_{cfg.get('selection_metric', 'rmse')}",
            "registry_version": outcome["registry_version"],
            "models": results,
        }
        Path(report_path).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    return outcome
