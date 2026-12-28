"""Appels à l'API mis en cache par session : succès gardés 60 s, échecs 15 s."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

import pandas as pd
import streamlit as st

from api_client import ApiClient, ApiError, api_url
from mesures import to_observations

SUCCESS_TTL: float = 60.0
FAILURE_TTL: float = 15.0
MAX_ENTRIES: int = 50
CACHE_KEY: str = "_api_cache"
MAX_OBSERVATIONS: int = 2_000
STEPS_PER_HOUR: int = 4


@dataclass(frozen=True)
class ApiResult:
    """Réponse de l'API, ou message d'erreur prêt à afficher."""

    data: dict[str, Any] | None = None
    error: str | None = None
    status_code: int | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def _key(method: str, args: tuple[Any, ...]) -> str:
    payload = json.dumps([method, api_url(), args], sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def call(method: str, *args: Any) -> ApiResult:
    """Appelle une méthode de ``ApiClient`` (``health``, ``predict_batch``...)."""
    store: dict[str, tuple[float, ApiResult]] = st.session_state.setdefault(
        CACHE_KEY, {}
    )
    key = _key(method, args)
    now = time.monotonic()
    if key in store:
        saved_at, result = store[key]
        if now - saved_at < (SUCCESS_TTL if result.ok else FAILURE_TTL):
            return result
    try:
        result = ApiResult(data=getattr(ApiClient(), method)(*args))
    except ApiError as exc:
        result = ApiResult(error=exc.message, status_code=exc.status_code)
    store.pop(key, None)
    store[key] = (now, result)
    while len(store) > MAX_ENTRIES:
        store.pop(next(iter(store)))
    return result


def clear() -> None:
    """Vide le cache (bouton « Actualiser »)."""
    st.session_state.pop(CACHE_KEY, None)


@dataclass(frozen=True)
class Batch:
    """Mesures ``[start, end)`` envoyées en une requête."""

    start: int
    end: int


def plan_batches(n: int, required: int, max_obs: int = MAX_OBSERVATIONS) -> list[Batch]:
    """Découpe ``n`` mesures en lots qui se chevauchent de ``required - 1`` mesures."""
    if required < 1 or max_obs < required:
        raise ValueError("Taille de lot incompatible avec le passé nécessaire.")
    batches: list[Batch] = []
    start = 0
    while n - start >= required:
        end = min(n, start + max_obs)
        batches.append(Batch(start, end))
        if end == n:
            break
        start = end - (required - 1)
    return batches


EMPTY_FORECASTS = pd.DataFrame(
    {
        "timestamp": pd.Series(dtype="datetime64[ns]"),
        "target_timestamp": pd.Series(dtype="datetime64[ns]"),
        "prediction_kwh": pd.Series(dtype=float),
    }
)


@dataclass(frozen=True)
class Forecasts:
    """Prévisions de l'API pour une période, ou l'erreur rencontrée."""

    frame: pd.DataFrame
    error: ApiResult | None = None
    model_name: str | None = None
    model_version: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


NO_FORECASTS = Forecasts(EMPTY_FORECASTS)


def forecasts(measurements: pd.DataFrame, required: int) -> Forecasts:
    """Prévisions pour chaque instant qui dispose d'assez de passé."""
    frames: list[pd.DataFrame] = []
    name = version = None
    for batch in plan_batches(len(measurements), required):
        result = call(
            "predict_batch", to_observations(measurements.iloc[batch.start : batch.end])
        )
        if not result.ok:
            return Forecasts(EMPTY_FORECASTS, error=result)
        name, version = result.data["model_name"], result.data["model_version"]
        frames.append(pd.DataFrame(result.data["predictions"]))
    if not frames:
        return Forecasts(EMPTY_FORECASTS, model_name=name, model_version=version)
    frame = pd.concat(frames, ignore_index=True)
    for column in ("timestamp", "target_timestamp"):
        frame[column] = pd.to_datetime(frame[column])
    frame["prediction_kwh"] = frame["prediction_kwh"].astype(float)
    return Forecasts(frame, model_name=name, model_version=version)


def horizon_label(minutes: int | None) -> str | None:
    """Horizon du modèle en clair (« 1 h », « 15 min »), ``None`` si inconnu."""
    if not minutes or minutes <= 0:
        return None
    if minutes % 60 == 0:
        return f"{minutes // 60} h"
    return f"{minutes} min"


@dataclass(frozen=True)
class ServiceState:
    """État du service de prévision, lu une fois par page."""

    online: bool
    info: ApiResult
    horizon: str | None
    required: int | None
    horizon_steps: int | None


def service_state() -> ServiceState:
    """Interroge l'état et la description du modèle (mis en cache)."""
    health = call("health")
    info = call("model_info")
    online = health.ok and bool(health.data.get("model_loaded")) and info.ok
    minutes = info.data.get("horizon_minutes") if info.ok else None
    required = info.data.get("required_observations") if info.ok else None
    steps = int(minutes) // 15 if minutes else None
    return ServiceState(online, info, horizon_label(minutes), required, steps)


def recent_forecasts(
    measurements: pd.DataFrame, state: ServiceState, hours: int
) -> Forecasts:
    """Prévisions couvrant les ``hours`` dernières heures et l'horizon à venir."""
    if not state.online:
        return NO_FORECASTS
    sent = hours * STEPS_PER_HOUR + state.horizon_steps + state.required - 1
    with st.spinner("Calcul des prévisions…"):
        return forecasts(measurements.tail(sent), state.required)


def forecasts_for_targets(
    measurements: pd.DataFrame,
    first: int,
    last: int,
    required: int,
    horizon_steps: int,
) -> Forecasts:
    """Prévisions dont l'instant prévu est entre les positions ``first`` et ``last``."""
    start = max(0, first - horizon_steps - required + 1)
    end = last - horizon_steps + 1
    if end - start < required:
        return NO_FORECASTS
    return forecasts(measurements.iloc[start:end], required)
