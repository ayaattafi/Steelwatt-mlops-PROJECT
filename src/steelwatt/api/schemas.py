"""Schémas Pydantic de l'API : une requête invalide est refusée en 422."""

from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field, model_validator

STEP = timedelta(minutes=15)
MAX_OBSERVATIONS = 2_000


class Observation(BaseModel):
    """Mesures d'un intervalle de 15 min, horodaté par sa fin."""

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime = Field(
        description="Fin de l'intervalle (ex. 2018-12-31T23:45:00)."
    )
    usage_kwh: float = Field(ge=0, description="Consommation de l'intervalle (kWh).")
    lagging_reactive_power_kvarh: float = Field(ge=0)
    leading_reactive_power_kvarh: float = Field(ge=0)
    lagging_power_factor: float = Field(ge=0, le=100, description="En %.")
    leading_power_factor: float = Field(ge=0, le=100, description="En %.")


class PredictRequest(BaseModel):
    """Dernières observations, de la plus ancienne à la plus récente."""

    model_config = ConfigDict(extra="forbid")

    observations: list[Observation] = Field(min_length=1, max_length=MAX_OBSERVATIONS)

    @model_validator(mode="after")
    def check_regular_sequence(self):
        stamps = [obs.timestamp for obs in self.observations]
        for previous, current in zip(stamps, stamps[1:]):
            if current - previous != STEP:
                raise ValueError(
                    "Les observations doivent se suivre au pas de 15 min, sans "
                    f"trou ni désordre (écart trouvé après {previous.isoformat()})."
                )
        return self


class BatchPredictRequest(PredictRequest):
    """Longue séquence : une prévision par instant qui a assez de passé."""


class ForecastPoint(BaseModel):
    timestamp: datetime
    target_timestamp: datetime
    prediction_kwh: float = Field(ge=0)


class BatchPredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_version: str | None
    n_predictions: int
    predictions: list[ForecastPoint]


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    timestamp: datetime
    target_timestamp: datetime
    prediction_kwh: float = Field(ge=0)
    model_name: str
    model_version: str | None


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_type: str
    model_version: str | None
    selection_metric: str | None
    validation_metrics: dict[str, float]
    horizon_minutes: int
    required_observations: int
    features: list[str]
