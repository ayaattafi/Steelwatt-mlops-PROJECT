"""Chargement du champion et calcul d'une prévision à partir d'observations.

Le service lit trois fichiers produits par le pipeline DVC :

* ``models/model.joblib`` : le champion (copie versionnée par DVC du modèle
  enregistré dans le Model Registry MLflow avec l'alias ``champion``) ;
* ``reports/train_metrics.json`` : son nom, sa version dans le registry et ses
  métriques de validation ;
* ``params.yaml`` : les paramètres des features (retards, horizon...).

Les chemins se règlent par variables d'environnement (``MODEL_PATH``,
``TRAIN_REPORT_PATH``, ``PARAMS_PATH``) : en Blue-Green, chaque couleur peut
ainsi servir une version différente du modèle.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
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
from steelwatt.models.context import predict_split
from steelwatt.params import load_params

DEFAULT_MODEL_PATH: str = "models/model.joblib"
DEFAULT_TRAIN_REPORT_PATH: str = "reports/train_metrics.json"
DEFAULT_PARAMS_PATH: str = "params.yaml"

# Nom des champs de l'API -> nom des colonnes du dataset d'origine.
FIELD_TO_COLUMN: dict[str, str] = {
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
    """Résultat d'une prévision."""

    timestamp: pd.Timestamp
    target_timestamp: pd.Timestamp
    value: float


class ModelService:
    """Champion chargé en mémoire, prêt à prévoir.

    Args:
        model: Modèle entraîné (pipeline scikit-learn ou prévisionniste).
        feature_params: Section ``features`` de ``params.yaml``.
        report: Contenu de ``reports/train_metrics.json``.
    """

    def __init__(
        self, model: Any, feature_params: dict[str, Any], report: dict[str, Any]
    ) -> None:
        self.model = model
        self.feature_params = feature_params
        self.report = report

    @classmethod
    def from_files(
        cls,
        model_path: str | Path | None = None,
        report_path: str | Path | None = None,
        params_path: str | Path | None = None,
    ) -> ModelService:
        """Charge le service depuis les fichiers (ou les variables d'environnement).

        Args:
            model_path: Champion joblib (défaut : ``MODEL_PATH``).
            report_path: Rapport d'entraînement (défaut : ``TRAIN_REPORT_PATH``).
            params_path: ``params.yaml`` (défaut : ``PARAMS_PATH``).

        Returns:
            Le service prêt à prévoir.
        """
        model_path = model_path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
        report_path = report_path or os.environ.get(
            "TRAIN_REPORT_PATH", DEFAULT_TRAIN_REPORT_PATH
        )
        params_path = params_path or os.environ.get("PARAMS_PATH", DEFAULT_PARAMS_PATH)
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))
        return cls(
            joblib.load(model_path), load_params(Path(params_path))["features"], report
        )

    @property
    def name(self) -> str:
        """Nom du modèle servi (ex. ``xgboost``)."""
        return str(self.report.get("champion", type(self.model).__name__))

    @property
    def version(self) -> str | None:
        """Version du modèle dans le Model Registry MLflow."""
        version = self.report.get("registry_version")
        return None if version is None else str(version)

    @property
    def model_type(self) -> str:
        """``tabular`` ou ``series`` (modèle de séries temporelles)."""
        return "series" if hasattr(self.model, "requires_context") else "tabular"

    @property
    def validation_metrics(self) -> dict[str, float]:
        """Métriques de validation du modèle servi."""
        entry = self.report.get("models", {}).get(self.name, {})
        metrics = entry.get("val", {})
        return {k: float(v) for k, v in metrics.items() if v == v}  # sans NaN

    @property
    def horizon_minutes(self) -> int:
        """Horizon de prévision en minutes."""
        return int(self.feature_params["horizon"] * STEP.total_seconds() // 60)

    @property
    def features(self) -> list[str]:
        """Features utilisées par les modèles tabulaires."""
        numeric, categorical = get_feature_columns(
            self.feature_params["lags"],
            self.feature_params["rolling_window"],
            self.feature_params["use_load_type"],
        )
        return numeric + categorical

    @property
    def required_observations(self) -> int:
        """Nombre minimum d'observations pour une prévision.

        Il faut assez de passé pour le plus grand retard (``lag_96`` : la veille
        à la même heure) et la moyenne glissante, plus le contexte propre aux
        modèles de séries temporelles (95 lignes pour un LSTM de 96 pas).
        """
        history = max(
            max(self.feature_params["lags"]), self.feature_params["rolling_window"] - 1
        )
        return history + 1 + getattr(self.model, "requires_context", 0)

    def to_frame(self, observations: list[dict[str, Any]]) -> pd.DataFrame:
        """Convertit les observations reçues au format du dataset d'origine.

        Args:
            observations: Observations validées par Pydantic (dictionnaires).

        Returns:
            Les colonnes brutes, calendrier recalculé depuis l'horodatage.
        """
        frame = pd.DataFrame(observations).rename(columns=FIELD_TO_COLUMN)
        stamps = pd.to_datetime(frame[TIMESTAMP])
        if stamps.dt.tz is not None:  # heure locale de l'usine, sans fuseau
            stamps = stamps.dt.tz_localize(None)
        frame[TIMESTAMP] = stamps.astype("datetime64[us]")
        calendar = calendar_columns(frame[TIMESTAMP])
        for col in calendar:
            frame[col] = calendar[col].to_numpy()
        return frame

    def _features(self, observations: list[dict[str, Any]]) -> pd.DataFrame:
        """Calcule les features complètes (sans retard manquant) des observations.

        Args:
            observations: Observations consécutives, de la plus ancienne à la
                plus récente.

        Returns:
            Une ligne de features par observation qui a assez de passé.

        Raises:
            NotEnoughObservationsError: Si la séquence est trop courte.
        """
        if len(observations) < self.required_observations:
            raise NotEnoughObservationsError(
                f"Le modèle {self.name} a besoin d'au moins "
                f"{self.required_observations} observations consécutives "
                f"({len(observations)} reçues)."
            )
        frame = self.to_frame(observations)
        p = self.feature_params
        features = compute_features(
            frame, p["horizon"], p["lags"], p["rolling_window"], p["use_load_type"]
        )
        return features.dropna(subset=self.features).reset_index(drop=True)

    def predict(self, observations: list[dict[str, Any]]) -> Prediction:
        """Prévoit la consommation 1 h après la **dernière** observation.

        Args:
            observations: Observations consécutives, de la plus ancienne à la
                plus récente.

        Returns:
            La prévision (positive ou nulle).

        Raises:
            NotEnoughObservationsError: Si la séquence est trop courte.
        """
        features = self._features(observations)
        # Dernière ligne + contexte éventuel (0 pour un modèle tabulaire).
        rows = features.tail(1 + getattr(self.model, "requires_context", 0))
        return self._to_predictions(rows, predict_split(self.model, rows))[-1]

    def predict_batch(self, observations: list[dict[str, Any]]) -> list[Prediction]:
        """Prévoit, en un seul calcul, chaque instant qui a assez de passé.

        Avec ``n`` observations, on obtient ``n - required_observations + 1``
        prévisions : la première pour l'instant où l'historique devient
        suffisant, la dernière pour la dernière observation. Chaque prévision
        n'utilise que les observations antérieures ou égales à son instant.

        Args:
            observations: Observations consécutives, de la plus ancienne à la
                plus récente.

        Returns:
            Les prévisions dans l'ordre chronologique.

        Raises:
            NotEnoughObservationsError: Si la séquence est trop courte.
        """
        features = self._features(observations)
        context = getattr(self.model, "requires_context", 0)
        values = np.asarray(predict_split(self.model, features))
        # Les premières lignes servent seulement de contexte aux modèles de séquence.
        return self._to_predictions(features.iloc[context:], values[context:])

    @staticmethod
    def _to_predictions(rows: pd.DataFrame, values: Any) -> list[Prediction]:
        """Associe chaque prévision à ses horodatages, bornée à 0 kWh.

        Une consommation ne peut pas être négative : les rares prévisions
        négatives du modèle sont ramenées à 0.
        """
        values = np.asarray(values, dtype=float)[-len(rows) :]
        return [
            Prediction(ts, target, max(float(value), 0.0))
            for ts, target, value in zip(
                rows[TIMESTAMP], rows[TARGET_TIMESTAMP], values
            )
        ]
