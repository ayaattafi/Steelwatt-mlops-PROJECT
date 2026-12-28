"""Chargement du champion et calcul des prévisions à partir des observations reçues.

Trois fichiers du pipeline DVC sont lus : models/model.joblib,
reports/train_metrics.json et params.yaml (chemins réglables par les variables
MODEL_PATH, TRAIN_REPORT_PATH et PARAMS_PATH).
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from steelwatt.data.validate import STEP
from steelwatt.features.build import (
    CURRENT_USAGE,
    ELECTRICAL_COLUMNS,
    TARGET_TIMESTAMP,
    TIMESTAMP,
    calendar_columns,
    compute_features,
    get_feature_columns,
)
from steelwatt.models.predict import context_rows, predict_with_history
from steelwatt.params import load_params

# Nom des champs de l'API -> nom des colonnes du dataset d'origine.
FIELD_TO_COLUMN = {
    "usage_kwh": CURRENT_USAGE,
    "lagging_reactive_power_kvarh": ELECTRICAL_COLUMNS[0],
    "leading_reactive_power_kvarh": ELECTRICAL_COLUMNS[1],
    "lagging_power_factor": ELECTRICAL_COLUMNS[2],
    "leading_power_factor": ELECTRICAL_COLUMNS[3],
}


class NotEnoughObservationsError(ValueError):
    """La séquence reçue est trop courte pour le modèle servi."""


@dataclass
class Prediction:
    timestamp: pd.Timestamp
    target_timestamp: pd.Timestamp
    value: float


def observations_to_frame(observations: list) -> pd.DataFrame:
    """Observations JSON -> colonnes du dataset brut, calendrier recalculé."""
    frame = pd.DataFrame(observations).rename(columns=FIELD_TO_COLUMN)
    stamps = pd.to_datetime(frame[TIMESTAMP])
    if stamps.dt.tz is not None:
        stamps = stamps.dt.tz_localize(None)
    frame[TIMESTAMP] = stamps.astype("datetime64[us]")
    calendar = calendar_columns(frame[TIMESTAMP])
    for col in calendar:
        frame[col] = calendar[col].to_numpy()
    return frame


class ModelService:
    def __init__(self, model, feature_params: dict, report: dict):
        self.model = model
        self.feature_params = feature_params
        self.report = report
        self.name = str(report.get("champion", type(model).__name__))
        version = report.get("registry_version")
        self.version = None if version is None else str(version)
        self.context_rows = context_rows(model)
        self.model_type = "series" if self.context_rows > 0 else "tabular"
        self.horizon_minutes = int(
            feature_params["horizon"] * STEP.total_seconds() // 60
        )
        numeric, categorical = get_feature_columns(
            feature_params["lags"],
            feature_params["rolling_window"],
            feature_params["use_load_type"],
        )
        self.features = numeric + categorical
        # Passé nécessaire au plus grand retard (+ la ligne courante), puis le
        # contexte propre au modèle de séquence (95 lignes pour un LSTM de 96 pas).
        history = max(max(feature_params["lags"]), feature_params["rolling_window"] - 1)
        self.required_observations = history + 1 + self.context_rows
        metrics = report.get("models", {}).get(self.name, {}).get("val", {})
        self.validation_metrics = {k: float(v) for k, v in metrics.items() if v == v}

    @classmethod
    def from_files(cls, model_path=None, report_path=None, params_path=None):
        model_path = model_path or os.environ.get("MODEL_PATH", "models/model.joblib")
        report_path = report_path or os.environ.get(
            "TRAIN_REPORT_PATH", "reports/train_metrics.json"
        )
        params_path = params_path or os.environ.get("PARAMS_PATH", "params.yaml")
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))
        return cls(
            joblib.load(model_path), load_params(params_path)["features"], report
        )

    def _features(self, observations: list) -> pd.DataFrame:
        """Features des observations, sans les lignes aux retards manquants."""
        if len(observations) < self.required_observations:
            raise NotEnoughObservationsError(
                f"Le modèle {self.name} a besoin d'au moins "
                f"{self.required_observations} observations consécutives "
                f"({len(observations)} reçues)."
            )
        p = self.feature_params
        features = compute_features(
            observations_to_frame(observations),
            p["horizon"],
            p["lags"],
            p["rolling_window"],
            p["use_load_type"],
        )
        return features.dropna(subset=self.features).reset_index(drop=True)

    def predict(self, observations: list) -> Prediction:
        """Prévision 1 h après la dernière observation."""
        features = self._features(observations)
        rows = features.tail(1 + self.context_rows)
        values = predict_with_history(self.model, rows)
        return self._to_predictions(rows, values)[-1]

    def predict_batch(self, observations: list) -> list:
        """Une prévision pour chaque instant qui dispose d'assez de passé."""
        features = self._features(observations)
        values = predict_with_history(self.model, features)
        # Les premières lignes servent seulement de contexte aux modèles de séquence.
        return self._to_predictions(
            features.iloc[self.context_rows :], values[self.context_rows :]
        )

    @staticmethod
    def _to_predictions(rows: pd.DataFrame, values) -> list:
        predictions = []
        for ts, target, value in zip(rows[TIMESTAMP], rows[TARGET_TIMESTAMP], values):
            # Une consommation ne peut pas être négative.
            predictions.append(Prediction(ts, target, max(float(value), 0.0)))
        return predictions
