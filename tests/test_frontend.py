"""Tests du front Streamlit : client HTTP et lecture du CSV.

Aucune vraie API n'est lancée : les réponses sont simulées (httpx.MockTransport
ou remplacement des méthodes du client), ou l'API est volontairement injoignable.
"""

from __future__ import annotations

import io
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

import api_client
from api_client import ApiClient, ApiError, format_validation_error
from mesures import (
    API_COLUMNS,
    EXAMPLE_CSV,
    CsvFormatError,
    compare_with_actuals,
    error_metrics,
    format_kwh,
    read_measurements,
    to_observations,
)


def _client(handler) -> ApiClient:
    """Client branché sur une API simulée."""
    return ApiClient("http://api.test", transport=httpx.MockTransport(handler))


# --- Client HTTP ---------------------------------------------------------------


def test_api_url_comes_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """L'adresse de l'API vient de API_URL, avec une valeur par défaut."""
    monkeypatch.delenv("API_URL", raising=False)
    assert api_client.api_url() == "http://localhost:8000"
    monkeypatch.setenv("API_URL", "http://api-blue:8000/")
    assert api_client.api_url() == "http://api-blue:8000"
    assert ApiClient().base_url == "http://api-blue:8000"


def test_predict_sends_observations() -> None:
    """/predict reçoit les observations et la réponse JSON est renvoyée."""
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = request.read()
        return httpx.Response(200, json={"prediction_kwh": 5.0})

    result = _client(handler).predict([{"usage_kwh": 1.0}])
    assert result == {"prediction_kwh": 5.0}
    assert seen["path"] == "/predict"
    assert b'"observations"' in seen["body"]


def test_unreachable_api_gives_french_message() -> None:
    """API arrêtée : message clair avec l'adresse et la commande de démarrage."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ApiError) as err:
        _client(handler).health()
    assert "injoignable" in err.value.message
    assert "http://api.test" in err.value.message
    assert "uvicorn" in err.value.message
    assert err.value.status_code is None


def test_timeout_gives_french_message() -> None:
    """API trop lente : message dédié."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ApiError, match="pas répondu à temps"):
        _client(handler).model_info()


def test_422_with_text_detail() -> None:
    """Refus métier (trop peu de mesures) : le message de l'API est affiché."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"detail": "il faut au moins 97 observations"})

    with pytest.raises(ApiError) as err:
        _client(handler).predict([])
    assert err.value.status_code == 422
    assert "au moins 97" in err.value.message


def test_422_pydantic_errors_are_translated() -> None:
    """Erreurs Pydantic : ligne du fichier, champ et message en français."""
    detail = [
        {
            "type": "greater_than_equal",
            "loc": ["body", "observations", 12, "usage_kwh"],
            "msg": "Input should be greater than or equal to 0",
            "ctx": {"ge": 0},
        },
        {
            "type": "value_error",
            "loc": ["body"],
            "msg": "Value error, Les observations doivent se suivre au pas de 15 min",
        },
    ]
    message = format_validation_error(detail)
    assert "Ligne 13, champ usage_kwh : doit être supérieur ou égal à 0" in message
    assert "Les observations doivent se suivre" in message
    assert "Value error" not in message


def test_422_error_list_is_truncated() -> None:
    """Au-delà de 5 erreurs, seul un résumé est affiché."""
    detail = [
        {"type": "missing", "loc": ["body", "observations", i, "usage_kwh"]}
        for i in range(8)
    ]
    message = format_validation_error(detail)
    assert message.count("valeur manquante") == 5
    assert "3 autre(s) erreur(s)" in message


def test_503_means_no_model() -> None:
    """503 : l'API tourne mais le modèle n'est pas chargé."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "Modèle non chargé."})

    with pytest.raises(ApiError, match="aucun modèle"):
        _client(handler).predict_batch([])


def test_health_returns_503_body() -> None:
    """/health en 503 n'est pas une erreur : l'état est renvoyé pour affichage."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503, json={"status": "unavailable", "model_loaded": False}
        )

    assert _client(handler).health()["model_loaded"] is False


def test_unexpected_status() -> None:
    """Toute autre erreur HTTP donne un message générique avec le code."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={})

    with pytest.raises(ApiError, match="code 500"):
        _client(handler).model_info()


# --- Lecture du CSV et métriques ----------------------------------------------


def test_example_csv_is_valid() -> None:
    """L'exemple fourni contient 192 mesures consécutives au bon format."""
    frame = read_measurements(EXAMPLE_CSV)
    assert len(frame) == 192
    assert tuple(frame.columns) == API_COLUMNS
    assert (frame["timestamp"].diff().dropna() == pd.Timedelta(minutes=15)).all()


def test_missing_columns_are_listed() -> None:
    """Une colonne manquante est nommée dans le message."""
    csv = io.StringIO("timestamp,usage_kwh\n2018-01-01 00:15:00,3.2\n")
    with pytest.raises(CsvFormatError, match="Colonnes manquantes : lagging"):
        read_measurements(csv)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "CSV lisible"),
        (",".join(API_COLUMNS) + "\n", "aucune mesure"),
        (",".join(API_COLUMNS) + "\npas-une-date,1,1,1,1,1\n", "dates illisibles"),
        (",".join(API_COLUMNS) + "\n2018-01-01 00:15:00,,1,1,1,1\n", "ligne 2"),
    ],
    ids=["vide", "sans-ligne", "date", "valeur-manquante"],
)
def test_invalid_csv_is_rejected(content: str, message: str) -> None:
    """Fichier vide, sans ligne, date illisible ou valeur manquante : refus clair."""
    with pytest.raises(CsvFormatError, match=message):
        read_measurements(io.StringIO(content))


def test_to_observations_is_a_plain_conversion() -> None:
    """La conversion garde les valeurs telles quelles, sans aucune feature."""
    frame = read_measurements(EXAMPLE_CSV).head(2)
    observations = to_observations(frame)
    assert set(observations[0]) == set(API_COLUMNS)
    assert observations[0]["timestamp"] == "2018-12-29T07:15:00"
    assert observations[0]["usage_kwh"] == pytest.approx(frame["usage_kwh"].iloc[0])


def test_comparison_and_metrics_on_known_values() -> None:
    """MAE et RMSE calculées seulement là où le réel est connu."""
    measurements = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2018-01-01 01:00", "2018-01-01 01:15"]),
            "usage_kwh": [10.0, 20.0],
        }
    )
    predictions = [
        {"target_timestamp": "2018-01-01T01:00:00", "prediction_kwh": 12.0},
        {"target_timestamp": "2018-01-01T01:15:00", "prediction_kwh": 16.0},
        {"target_timestamp": "2018-01-01T01:30:00", "prediction_kwh": 99.0},
    ]
    comparison = compare_with_actuals(predictions, measurements)
    assert np.isnan(comparison["reel"].iloc[2])  # pas encore de réel
    metrics = error_metrics(comparison)
    assert metrics == {"mae": 3.0, "rmse": pytest.approx(np.sqrt(10.0)), "n": 2}
    assert error_metrics(comparison.iloc[[2]]) is None


def test_format_kwh_uses_french_notation() -> None:
    """Virgule décimale et espace pour les milliers."""
    assert format_kwh(1234.5) == "1 234,50 kWh"
