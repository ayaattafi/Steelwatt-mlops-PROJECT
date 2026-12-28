"""API FastAPI de prévision : /predict, /predict/batch, /health, /metrics, /model-info.

uvicorn steelwatt.api.main:app --host 0.0.0.0 --port 8000
"""

import logging
import time

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from steelwatt.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ForecastPoint,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from steelwatt.api.service import ModelService, NotEnoughObservationsError

logger = logging.getLogger(__name__)

PREDICTIONS = Counter(
    "steelwatt_predictions_total", "Prévisions servies.", ["model", "version"]
)
ERRORS = Counter(
    "steelwatt_prediction_errors_total", "Requêtes /predict refusées.", ["reason"]
)
LATENCY = Histogram(
    "steelwatt_prediction_latency_seconds",
    "Durée d'une requête de prévision.",
    ["endpoint"],
)
BATCH_SIZE = Histogram(
    "steelwatt_batch_size",
    "Nombre de prévisions par requête /predict/batch.",
    buckets=(1, 10, 50, 100, 250, 500, 1000, 2000),
)
LAST_PREDICTION = Gauge(
    "steelwatt_last_prediction_kwh", "Dernière consommation prévue (kWh)."
)
MODEL_LOADED = Gauge("steelwatt_model_loaded", "1 si un modèle est chargé.")
MODEL_INFO = Gauge(
    "steelwatt_model_info", "Modèle servi.", ["model", "version", "type"]
)


def load_service():
    """Charge le champion ; renvoie None si le modèle est absent ou illisible."""
    try:
        return ModelService.from_files()
    except ImportError as exc:
        logger.error(
            "Bibliothèque absente (%s) : construire l'image avec WITH_SERIES=true.", exc
        )
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Modèle non chargé : %s", exc)
    return None


def create_app(service: ModelService = None) -> FastAPI:
    """Construit l'application ; ``service`` permet d'injecter un modèle (tests)."""
    if service is None:
        service = load_service()
    MODEL_LOADED.set(1 if service else 0)
    if service:
        MODEL_INFO.labels(service.name, str(service.version), service.model_type).set(1)

    app = FastAPI(
        title="SteelWatt API",
        description="Prévision à t + 1 h de la consommation électrique d'une aciérie.",
        version="1.0.0",
    )

    def get_service() -> ModelService:
        if service is None:
            raise HTTPException(status_code=503, detail="Modèle non chargé.")
        return service

    def to_dicts(payload: PredictRequest) -> list:
        return [obs.model_dump() for obs in payload.observations]

    @app.exception_handler(RequestValidationError)
    async def count_invalid_requests(request: Request, exc: RequestValidationError):
        if request.url.path in ("/predict", "/predict/batch"):
            ERRORS.labels("invalid_input").inc()
        return await request_validation_exception_handler(request, exc)

    @app.get("/health", response_model=HealthResponse)
    def health(response: Response):
        if service is None:
            response.status_code = 503
            return HealthResponse(status="unavailable", model_loaded=False)
        return HealthResponse(status="ok", model_loaded=True)

    @app.get("/model-info", response_model=ModelInfoResponse)
    def model_info():
        svc = get_service()
        return ModelInfoResponse(
            model_name=svc.name,
            model_type=svc.model_type,
            model_version=svc.version,
            selection_metric=svc.report.get("selection_metric"),
            validation_metrics=svc.validation_metrics,
            horizon_minutes=svc.horizon_minutes,
            required_observations=svc.required_observations,
            features=svc.features,
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest):
        svc = get_service()
        start = time.perf_counter()
        try:
            result = svc.predict(to_dicts(payload))
        except NotEnoughObservationsError as exc:
            ERRORS.labels("not_enough_observations").inc()
            raise HTTPException(status_code=422, detail=str(exc))
        LATENCY.labels("predict").observe(time.perf_counter() - start)
        PREDICTIONS.labels(svc.name, str(svc.version)).inc()
        LAST_PREDICTION.set(result.value)
        return PredictResponse(
            timestamp=result.timestamp,
            target_timestamp=result.target_timestamp,
            prediction_kwh=result.value,
            model_name=svc.name,
            model_version=svc.version,
        )

    @app.post("/predict/batch", response_model=BatchPredictResponse)
    def predict_batch(payload: BatchPredictRequest):
        svc = get_service()
        start = time.perf_counter()
        try:
            results = svc.predict_batch(to_dicts(payload))
        except NotEnoughObservationsError as exc:
            ERRORS.labels("not_enough_observations").inc()
            raise HTTPException(status_code=422, detail=str(exc))
        LATENCY.labels("predict_batch").observe(time.perf_counter() - start)
        BATCH_SIZE.observe(len(results))
        PREDICTIONS.labels(svc.name, str(svc.version)).inc(len(results))
        LAST_PREDICTION.set(results[-1].value)
        points = [
            ForecastPoint(
                timestamp=r.timestamp,
                target_timestamp=r.target_timestamp,
                prediction_kwh=r.value,
            )
            for r in results
        ]
        return BatchPredictResponse(
            model_name=svc.name,
            model_version=svc.version,
            n_predictions=len(points),
            predictions=points,
        )

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
