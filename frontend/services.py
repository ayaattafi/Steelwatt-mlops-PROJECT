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

import streamlit as st

from api_client import ApiClient, ApiError, api_url

SUCCESS_TTL: float = 60.0
FAILURE_TTL: float = 15.0
MAX_ENTRIES: int = 50
CACHE_KEY: str = "_api_cache"


@dataclass(frozen=True)
class ApiResult:
    """Réponse de l'API, ou message d'erreur prêt à afficher."""

    data: dict[str, Any] | None = None
    error: str | None = None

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
        result = ApiResult(error=exc.message)
    store.pop(key, None)
    store[key] = (now, result)  # en dernière position : le plus récent
    while len(store) > MAX_ENTRIES:  # garde les plus récents
        store.pop(next(iter(store)))
    return result


def clear() -> None:
    """Vide le cache (bouton « Actualiser »)."""
    st.session_state.pop(CACHE_KEY, None)
