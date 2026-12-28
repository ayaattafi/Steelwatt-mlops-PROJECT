"""Appels à l'API mis en cache pour le tableau de bord.

Chaque page relit ces résultats sans rappeler l'API à chaque clic : une
réponse réussie est gardée 60 s, un échec 15 s (une API arrêtée n'est pas
réinterrogée en boucle). Le cache est propre à chaque session du navigateur.
Les erreurs restent les messages français de ``api_client``.
"""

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


@dataclass(frozen=True)
class ApiResult:
    """Réponse de l'API, ou message d'erreur prêt à afficher."""

    data: dict[str, Any] | None = None
    error: str | None = None
    status_code: int | None = None  # code HTTP de l'erreur (None : injoignable)

    @property
    def ok(self) -> bool:
        """Vrai si l'appel a réussi."""
        return self.error is None


def _key(method: str, args: tuple[Any, ...]) -> str:
    """Clé de cache : méthode, adresse de l'API et empreinte des arguments."""
    payload = json.dumps([method, api_url(), args], sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def call(method: str, *args: Any) -> ApiResult:
    """Appelle l'API (``health``, ``model_info``, ``predict``, ``predict_batch``).

    Args:
        method: Méthode de :class:`api_client.ApiClient`.
        *args: Arguments (ex. la liste des observations).

    Returns:
        Le résultat, réussi ou non (avec son message d'erreur).
    """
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
    store[key] = (now, result)  # en dernière position : le plus récent
    while len(store) > MAX_ENTRIES:  # garde les plus récents
        store.pop(next(iter(store)))
    return result


def clear() -> None:
    """Vide le cache (bouton « Actualiser »)."""
    st.session_state.pop(CACHE_KEY, None)


# --- Prévisions sur une longue période -----------------------------------------

# Limite de l'API par requête (miroir de ``MAX_OBSERVATIONS`` côté API).
MAX_OBSERVATIONS: int = 2_000


@dataclass(frozen=True)
class Batch:
    """Un lot de mesures envoyé en une requête.

    Les mesures ``[start, end)`` sont envoyées ; l'API renvoie une prévision
    pour chaque instant ``[start + required - 1, end - 1]``.
    """

    start: int
    end: int


def plan_batches(n: int, required: int, max_obs: int = MAX_OBSERVATIONS) -> list[Batch]:
    """Découpe ``n`` mesures en lots qui se chevauchent, sans doublon ni trou.

    Chaque lot reprend les ``required - 1`` dernières mesures du lot précédent :
    ce passé sert seulement de contexte, si bien que les instants prévus se
    suivent exactement d'un lot à l'autre.

    Args:
        n: Nombre de mesures.
        required: Mesures nécessaires pour une prévision (lu depuis l'API).
        max_obs: Mesures maximum par requête.

    Returns:
        Les lots, vides si ``n < required``.

    Raises:
        ValueError: Si un lot ne peut pas contenir ``required`` mesures.
    """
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


@dataclass(frozen=True)
class Forecasts:
    """Prévisions de l'API pour toute une période, ou l'erreur rencontrée."""

    frame: pd.DataFrame  # colonnes timestamp, target_timestamp, prediction_kwh
    error: ApiResult | None = None
    model_name: str | None = None
    model_version: str | None = None

    @property
    def ok(self) -> bool:
        """Vrai si toutes les prévisions ont été obtenues."""
        return self.error is None


EMPTY_FORECASTS = pd.DataFrame(
    {
        "timestamp": pd.Series(dtype="datetime64[ns]"),
        "target_timestamp": pd.Series(dtype="datetime64[ns]"),
        "prediction_kwh": pd.Series(dtype=float),
    }
)


def forecasts(measurements: pd.DataFrame, required: int) -> Forecasts:
    """Prévisions de l'API pour chaque instant qui dispose d'assez de passé.

    Args:
        measurements: Mesures triées au pas de 15 min.
        required: Mesures nécessaires pour une prévision (``/model-info``).

    Returns:
        Les prévisions concaténées, ou la première erreur rencontrée.
    """
    frames: list[pd.DataFrame] = []
    name = version = None
    for batch in plan_batches(len(measurements), required):
        result = call(
            "predict_batch",
            to_observations(measurements.iloc[batch.start : batch.end]),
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

    online: bool | None  # None : inconnu
    info: ApiResult
    horizon: str | None
    required: int | None


def service_state() -> ServiceState:
    """Interroge l'état et la description du modèle (mis en cache)."""
    health = call("health")
    info = call("model_info")
    online = health.ok and bool(health.data.get("model_loaded")) and info.ok
    minutes = info.data.get("horizon_minutes") if info.ok else None
    required = info.data.get("required_observations") if info.ok else None
    return ServiceState(online, info, horizon_label(minutes), required)


def forecasts_for_targets(
    measurements: pd.DataFrame,
    first: int,
    last: int,
    required: int,
    horizon_steps: int,
) -> Forecasts:
    """Prévisions dont l'instant prévu est entre les positions ``first`` et ``last``.

    N'envoie que les mesures utiles : la prévision de la position ``p`` est
    faite à ``p - horizon_steps`` avec les ``required`` mesures qui précèdent.
    Les premiers instants d'un fichier peuvent rester sans prévision.
    """
    start = max(0, first - horizon_steps - required + 1)
    end = last - horizon_steps + 1  # exclu
    if end - start < required:
        return Forecasts(EMPTY_FORECASTS)
    return forecasts(measurements.iloc[start:end], required)
