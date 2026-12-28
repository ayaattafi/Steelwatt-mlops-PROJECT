"""Schémas Pydantic des requêtes et réponses de l'API.

Pydantic vérifie chaque requête avant qu'elle n'atteigne le modèle : types,
bornes physiques (consommation positive, facteur de puissance entre 0 et
100 %) et régularité de la séquence (pas de 15 min, sans trou ni désordre).
Une requête invalide est refusée avec le code HTTP 422 et un message clair.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field, model_validator

STEP = timedelta(minutes=15)
MAX_OBSERVATIONS: int = 2_000


class Observation(BaseModel):
    """Mesures d'un intervalle de 15 min, horodaté par sa **fin**."""

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime = Field(
        description="Fin de l'intervalle de 15 min (ex. 2018-12-31T23:45:00)."
    )
    usage_kwh: float = Field(ge=0, description="Consommation de l'intervalle (kWh).")
    lagging_reactive_power_kvarh: float = Field(ge=0)
    leading_reactive_power_kvarh: float = Field(ge=0)
    lagging_power_factor: float = Field(ge=0, le=100, description="En %.")
    leading_power_factor: float = Field(ge=0, le=100, description="En %.")


class PredictRequest(BaseModel):
    """Séquence des dernières observations, de la plus ancienne à la plus récente.

    La prévision porte sur la consommation 1 h après la **dernière** observation.
    Le nombre minimum d'observations dépend du modèle servi (voir
    ``/model-info``) : 97 pour le champion actuel, car la feature ``lag_96``
    demande la valeur de la veille à la même heure (96 pas avant) en plus de
    l'instant courant.
    """

    model_config = ConfigDict(extra="forbid")

    observations: list[Observation] = Field(min_length=1, max_length=MAX_OBSERVATIONS)

    @model_validator(mode="after")
    def check_regular_sequence(self) -> PredictRequest:
        """Refuse une séquence désordonnée ou trouée (pas ≠ 15 min)."""
        stamps = [obs.timestamp for obs in self.observations]
        for previous, current in zip(stamps, stamps[1:]):
            if current - previous != STEP:
                raise ValueError(
                    "Les observations doivent se suivre au pas de 15 min, sans "
                    f"trou ni désordre (écart trouvé après {previous.isoformat()})."
                )
        return self


class BatchPredictRequest(PredictRequest):
    """Longue séquence d'observations, pour prévoir de nombreux instants d'un coup.

    Mêmes règles que ``/predict`` (pas de 15 min, bornes physiques). Avec ``n``
    observations, l'API renvoie ``n - required_observations + 1`` prévisions :
    une pour chaque instant qui dispose d'assez de passé. Exemple : 192
    observations donnent 96 prévisions, soit une journée au pas de 15 min.
    """


class ForecastPoint(BaseModel):
    """Une prévision d'un lot."""

    timestamp: datetime = Field(description="Instant de la prévision (t).")
    target_timestamp: datetime = Field(description="Instant prévu (t + 1 h).")
    prediction_kwh: float = Field(ge=0)


class BatchPredictResponse(BaseModel):
    """Prévisions renvoyées par ``/predict/batch``, dans l'ordre chronologique."""

    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_version: str | None
    n_predictions: int
    predictions: list[ForecastPoint]


class PredictResponse(BaseModel):
    """Prévision renvoyée par ``/predict``."""

    model_config = ConfigDict(protected_namespaces=())

    timestamp: datetime = Field(description="Dernière observation reçue.")
    target_timestamp: datetime = Field(description="Instant prévu (t + 1 h).")
    prediction_kwh: float = Field(ge=0)
    model_name: str
    model_version: str | None


class HealthResponse(BaseModel):
    """État du service."""

    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    """Description du modèle servi."""

    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_type: str
    model_version: str | None
    selection_metric: str | None
    validation_metrics: dict[str, float]
    horizon_minutes: int
    required_observations: int
    features: list[str]
