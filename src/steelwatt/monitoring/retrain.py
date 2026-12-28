"""Réentraînement : les challengers apprennent aussi sur les jours récents.

Le meilleur challenger est comparé au champion servi sur la MAE des derniers
jours ; s'il fait mieux, il devient le nouveau champion (registry + fichiers).
"""

import json
from pathlib import Path

import joblib
import pandas as pd

from steelwatt.features.build import TARGET
from steelwatt.models.metrics import regression_metrics
from steelwatt.models.pipelines import MODEL_NAMES
from steelwatt.models.predict import predict_with_history
from steelwatt.models.train import register_champion, set_tracking_uri, train_models
from steelwatt.monitoring.production import ROWS_PER_DAY


def retrain(
    train: pd.DataFrame,
    val: pd.DataFrame,
    recent: pd.DataFrame,
    params: dict,
    model_path,
    report_path,
    validation_days: int,
    model_names=MODEL_NAMES,
) -> dict:
    set_tracking_uri()
    recent = recent.drop(columns="prediction", errors="ignore")
    # Les derniers jours servent à départager, le reste rejoint l'entraînement.
    cut = max(len(recent) - validation_days * ROWS_PER_DAY, 0)
    new_train = pd.concat([train, val, recent.iloc[:cut]], ignore_index=True)
    new_val = recent.iloc[cut:].reset_index(drop=True)

    champion = joblib.load(model_path)
    champion_pred = predict_with_history(champion, new_val, new_train)
    champion_mae = regression_metrics(new_val[TARGET], champion_pred)["mae"]

    name, model, results, uri = train_models(
        new_train, new_val, params, model_names=model_names
    )
    challenger_mae = results[name]["val"]["mae"]
    promoted = challenger_mae < champion_mae
    outcome = {
        "champion_mae": champion_mae,
        "challenger": name,
        "challenger_mae": challenger_mae,
        "promoted": bool(promoted),
        "registry_version": None,
        "n_train": int(len(new_train)),
        "n_val": int(len(new_val)),
    }
    if promoted:
        cfg = params["train"]
        version = register_champion(
            uri, cfg["registered_model_name"], results[name]["val"], name
        )
        outcome["registry_version"] = version
        joblib.dump(model, model_path)
        report = {
            "champion": name,
            "selection_metric": f"val_{cfg.get('selection_metric', 'rmse')}",
            "registry_version": version,
            "models": results,
        }
        Path(report_path).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    return outcome
