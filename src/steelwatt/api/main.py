"""API FastAPI de prévision de la consommation à t + 1 h.

Routes :

* ``POST /predict`` : prévision à partir des dernières observations ;
* ``POST /predict/batch`` : une prévision par instant d'une longue séquence ;
* ``GET /health`` : état du service (200 si le modèle est chargé, 503 sinon) ;
* ``GET /metrics`` : compteurs au format Prometheus ;
* ``GET /model-info`` : modèle servi, version et métriques de validation.

Lancement ::

    uvicorn steelwatt.api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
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
    "Durée de traitement d'une requête de prévision.",
    ["endpoint"],
)
BATCH_SIZE = Histogram(
    "steelwatt_batch_size",
    "Nombre de prévisions par requête /predict/batch.",
    buckets=(1, 10, 50, 100, 250, 500, 1000, 2000),
)
PREDICT_PATHS: tuple[str, ...] = ("/predict", "/predict/batch")
LAST_PREDICTION = Gauge(
    "steelwatt_last_prediction_kwh", "Dernière consommation prévue (kWh)."
)
MODEL_LOADED = Gauge("steelwatt_model_loaded", "1 si un modèle est chargé.")
MODEL_INFO = Gauge(
    "steelwatt_model_info", "Modèle servi (valeur 1).", ["model", "version", "type"]
)


def create_app(service: ModelService | None = None) -> FastAPI:
    """Construit l'application.

    Args:
        service: Service déjà chargé (tests) ; sinon le champion est chargé au
            démarrage depuis les fichiers du pipeline.

    Returns:
        L'application FastAPI.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Charge le modèle une seule fois, au démarrage du serveur."""
        loaded = service
        if loaded is None:
            try:
                loaded = ModelService.from_files()
            except ImportError as exc:
                # Ex. champion LSTM dans une image construite sans PyTorch.
                logger.error(
                    "Modèle non chargé, bibliothèque absente (%s). Pour un modèle "
                    "de séries temporelles, construire l'image avec "
                    "--build-arg WITH_SERIES=true.",
                    exc,
                )
            except (OSError, ValueError, KeyError) as exc:
                # Le serveur démarre quand même : /health signale l'indisponibilité.
                logger.error("Modèle non chargé : %s", exc)
        app.state.service = loaded
        MODEL_LOADED.set(1 if loaded else 0)
        if loaded:
            MODEL_INFO.labels(loaded.name, str(loaded.version), loaded.model_type).set(
                1
            )
            logger.info("Modèle chargé : %s v%s", loaded.name, loaded.version)
        yield

    app = FastAPI(
        title="SteelWatt API",
        description="Prévision à t + 1 h de la consommation électrique d'une aciérie.",
        version="1.0.0",
        lifespan=lifespan,
    )

    def get_service(request: Request) -> ModelService:
        """Renvoie le service chargé, ou une erreur 503 s'il manque."""
        loaded = getattr(request.app.state, "service", None)
        if loaded is None:
            raise HTTPException(status_code=503, detail="Modèle non chargé.")
        return loaded

    @app.exception_handler(RequestValidationError)
    async def count_invalid_requests(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Compte les requêtes refusées par Pydantic, puis répond en 422."""
        if request.url.path in PREDICT_PATHS:
            ERRORS.labels("invalid_input").inc()
        return await request_validation_exception_handler(request, exc)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request, response: Response) -> HealthResponse:
        """Indique si le service peut répondre aux prévisions."""
        loaded = getattr(request.app.state, "service", None) is not None
        if not loaded:
            response.status_code = 503
        return HealthResponse(
            status="ok" if loaded else "unavailable", model_loaded=loaded
        )

    @app.get("/model-info", response_model=ModelInfoResponse)
    def model_info(request: Request) -> ModelInfoResponse:
        """Décrit le modèle servi."""
        svc = get_service(request)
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
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        """Prévoit la consommation 1 h après la dernière observation."""
        svc = get_service(request)
        start = time.perf_counter()
        try:
            result = svc.predict([obs.model_dump() for obs in payload.observations])
        except NotEnoughObservationsError as exc:
            ERRORS.labels("not_enough_observations").inc()
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        LATENCY.labels("predict").observe(time.perf_counter() - start)
        PREDICTIONS.labels(svc.name, str(svc.version)).inc()
        LAST_PREDICTION.set(result.value)
        return PredictResponse(
            timestamp=result.timestamp.to_pydatetime(),
            target_timestamp=result.target_timestamp.to_pydatetime(),
            prediction_kwh=result.value,
            model_name=svc.name,
            model_version=svc.version,
        )

    @app.post("/predict/batch", response_model=BatchPredictResponse)
    def predict_batch(
        payload: BatchPredictRequest, request: Request
    ) -> BatchPredictResponse:
        """Prévoit chaque instant d'une séquence qui dispose d'assez de passé."""
        svc = get_service(request)
        start = time.perf_counter()
        try:
            results = svc.predict_batch(
                [obs.model_dump() for obs in payload.observations]
            )
        except NotEnoughObservationsError as exc:
            ERRORS.labels("not_enough_observations").inc()
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        LATENCY.labels("predict_batch").observe(time.perf_counter() - start)
        BATCH_SIZE.observe(len(results))
        PREDICTIONS.labels(svc.name, str(svc.version)).inc(len(results))
        LAST_PREDICTION.set(results[-1].value)
        return BatchPredictResponse(
            model_name=svc.name,
            model_version=svc.version,
            n_predictions=len(results),
            predictions=[
                ForecastPoint(
                    timestamp=r.timestamp.to_pydatetime(),
                    target_timestamp=r.target_timestamp.to_pydatetime(),
                    prediction_kwh=r.value,
                )
                for r in results
            ],
        )

    @app.get("/metrics")
    def metrics() -> Response:
        """Expose les compteurs au format texte de Prometheus."""
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
