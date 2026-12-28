"""Client HTTP de l'API SteelWatt : le seul point de contact du front avec l'API.

Le front ne charge jamais le modèle et ne calcule aucune feature : il envoie
les mesures à l'API et affiche ses réponses. Chaque erreur (API arrêtée,
requête refusée, modèle absent) est traduite en un message français clair.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_API_URL: str = "http://localhost:8000"
TIMEOUT_SECONDS: float = 30.0
START_COMMAND: str = "uvicorn steelwatt.api.main:app --port 8000"
MAX_ERRORS_SHOWN: int = 5

# Erreurs Pydantic les plus courantes -> message français.
PYDANTIC_MESSAGES: dict[str, str] = {
    "greater_than_equal": "doit être supérieur ou égal à {ge}",
    "less_than_equal": "doit être inférieur ou égal à {le}",
    "missing": "valeur manquante",
    "extra_forbidden": "colonne inconnue de l'API",
    "float_parsing": "doit être un nombre",
    "float_type": "doit être un nombre",
    "datetime_parsing": "date invalide",
    "datetime_from_date_parsing": "date invalide",
    "datetime_type": "date invalide",
    "too_long": "trop de mesures (maximum {max_length})",
    "too_short": "aucune mesure envoyée",
}


def api_url() -> str:
    """Adresse de l'API, lue dans la variable d'environnement ``API_URL``.

    Returns:
        L'adresse sans barre finale (par défaut ``http://localhost:8000``).
    """
    return os.environ.get("API_URL", DEFAULT_API_URL).rstrip("/")


class ApiError(Exception):
    """Erreur d'appel à l'API, avec un message prêt à afficher.

    Args:
        message: Message en français destiné à l'utilisateur.
        status_code: Code HTTP renvoyé (``None`` si l'API est injoignable).
    """

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _location(loc: list[Any]) -> str:
    """Décrit l'endroit d'une erreur Pydantic (« Ligne 13, champ usage_kwh »)."""
    parts = []
    for i, item in enumerate(loc):
        if item == "observations" and i + 1 < len(loc) and isinstance(loc[i + 1], int):
            parts.append(f"Ligne {loc[i + 1] + 1}")
    fields = [str(x) for x in loc if isinstance(x, str) and x not in ("body",)]
    fields = [f for f in fields if f != "observations"]
    if fields:
        parts.append(f"champ {fields[-1]}")
    return ", ".join(parts)


def format_validation_error(detail: Any) -> str:
    """Traduit le détail d'une réponse 422 en message lisible.

    Args:
        detail: Champ ``detail`` de la réponse (texte ou liste d'erreurs Pydantic).

    Returns:
        Le message en français.
    """
    if isinstance(detail, str):
        return f"Requête refusée par l'API : {detail}"
    lines = []
    for err in list(detail)[:MAX_ERRORS_SHOWN]:
        template = PYDANTIC_MESSAGES.get(err.get("type", ""))
        if template:
            message = template.format(**err.get("ctx", {}))
        else:
            message = str(err.get("msg", "valeur invalide"))
            message = message.removeprefix("Value error, ")
        where = _location(err.get("loc", []))
        lines.append(f"{where} : {message}" if where else message)
    extra = len(detail) - MAX_ERRORS_SHOWN
    if extra > 0:
        lines.append(f"... et {extra} autre(s) erreur(s).")
    return "Données refusées par l'API :\n- " + "\n- ".join(lines)


class ApiClient:
    """Appels aux routes de l'API.

    Args:
        base_url: Adresse de l'API (par défaut : variable ``API_URL``).
        transport: Transport HTTP de remplacement (tests).
        timeout: Délai maximum d'attente d'une réponse, en secondes.
    """

    def __init__(
        self,
        base_url: str | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float = TIMEOUT_SECONDS,
    ) -> None:
        self.base_url = (base_url or api_url()).rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url, transport=transport, timeout=timeout
        )

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        accepted: tuple[int, ...] = (),
    ) -> dict[str, Any]:
        """Envoie une requête et renvoie la réponse JSON.

        Args:
            method: ``GET`` ou ``POST``.
            path: Route de l'API.
            payload: Corps JSON éventuel.
            accepted: Codes d'erreur dont la réponse est quand même renvoyée.

        Returns:
            La réponse JSON.

        Raises:
            ApiError: Si l'API est injoignable ou refuse la requête.
        """
        try:
            response = self._client.request(method, path, json=payload)
        except httpx.TimeoutException as exc:
            raise ApiError(
                f"L'API ({self.base_url}) n'a pas répondu à temps. Réessayez "
                "dans un instant ou envoyez moins de mesures."
            ) from exc
        except httpx.TransportError as exc:
            raise ApiError(
                f"L'API est injoignable à l'adresse {self.base_url}. Vérifiez "
                f"qu'elle est démarrée (commande : {START_COMMAND}) et que la "
                "variable API_URL est correcte."
            ) from exc
        status = response.status_code
        if status < 400 or status in accepted:
            return response.json()
        if status == 422:
            raise ApiError(format_validation_error(response.json().get("detail")), 422)
        if status == 503:
            raise ApiError(
                "L'API est démarrée, mais aucun modèle n'est chargé. Lancez le "
                "pipeline (dvc repro) ou récupérez le modèle (dvc pull), puis "
                "redémarrez l'API.",
                503,
            )
        raise ApiError(f"Erreur inattendue de l'API (code {status}).", status)

    def health(self) -> dict[str, Any]:
        """État du service (la réponse 503 « modèle absent » est renvoyée)."""
        return self._request("GET", "/health", accepted=(503,))

    def model_info(self) -> dict[str, Any]:
        """Description du modèle servi."""
        return self._request("GET", "/model-info")

    def predict(self, observations: list[dict[str, Any]]) -> dict[str, Any]:
        """Prévision 1 h après la dernière mesure."""
        return self._request("POST", "/predict", {"observations": observations})

    def predict_batch(self, observations: list[dict[str, Any]]) -> dict[str, Any]:
        """Une prévision par instant de la séquence."""
        return self._request("POST", "/predict/batch", {"observations": observations})
