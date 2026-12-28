"""Tests du tableau de bord v2 : calculs, cache des appels et page Accueil.

Aucune vraie API : réponses simulées, ou API volontairement injoignable.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from analyses import (
    MIN_BASE_FOR_PERCENT,
    last_hours,
    latest_reading,
    peak,
    period_label,
    variation,
)
from api_client import ApiClient
from mesures import DASHBOARD_EXAMPLE_CSV, LOAD_TYPE, read_measurements, to_observations
from ui import fmt

APP = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
DOWN_URL = "http://127.0.0.1:9"
MODEL_INFO = {
    "model_name": "xgboost",
    "model_type": "tabular",
    "model_version": "5",
    "selection_metric": "val_rmse",
    "validation_metrics": {"rmse": 13.11, "mae": 6.59},
    "horizon_minutes": 60,
    "required_observations": 97,
    "features": ["Usage_kWh"],
}


@pytest.fixture(scope="module")
def example() -> pd.DataFrame:
    """Fixture : l'exemple de 4 semaines du tableau de bord."""
    return read_measurements(DASHBOARD_EXAMPLE_CSV)


def _measures(values: list[float]) -> pd.DataFrame:
    """Petite série au pas de 15 min."""
    stamps = pd.date_range("2018-01-01 00:15", periods=len(values), freq="15min")
    return pd.DataFrame({"timestamp": stamps, "usage_kwh": values})


# --- Données et calculs --------------------------------------------------------


def test_dashboard_example_has_four_weeks(example: pd.DataFrame) -> None:
    """L'exemple couvre 28 jours complets au pas de 15 min, avec load_type."""
    assert len(example) == 28 * 96
    assert (example["timestamp"].diff().dropna() == pd.Timedelta(minutes=15)).all()
    assert set(example[LOAD_TYPE]) == {"Light_Load", "Medium_Load", "Maximum_Load"}


def test_load_type_is_never_sent_to_the_api(example: pd.DataFrame) -> None:
    """La colonne facultative reste côté front (l'API refuse les champs inconnus)."""
    assert LOAD_TYPE not in to_observations(example.head(3))[0]


def test_latest_reading_and_peak() -> None:
    """Dernière mesure et pic des dernières heures, avec leur horodatage."""
    data = _measures([5.0, 80.0, 3.0] + [1.0] * 96)
    assert latest_reading(data).value == 1.0
    # Le pic de 80 kWh est sorti de la fenêtre des 24 dernières heures.
    assert peak(data, hours=24).value == 1.0
    assert peak(data, hours=25).value == 80.0
    assert peak(data, hours=25).timestamp == pd.Timestamp("2018-01-01 00:30")
    assert len(last_hours(data, 24)) == 96


def test_variation_percent_only_on_meaningful_base() -> None:
    """Variation en % seulement si la consommation actuelle est significative."""
    assert variation(4.0, 5.0).delta_pct == pytest.approx(25.0)
    assert variation(4.0, 5.0).delta_kwh == pytest.approx(1.0)
    low = variation(MIN_BASE_FOR_PERCENT / 2, 3.0)
    assert low.delta_pct is None
    assert low.delta_kwh == pytest.approx(2.5)


def test_period_label_and_french_format(example: pd.DataFrame) -> None:
    """Période lisible et nombres à la française avec unité."""
    assert period_label(example) == "03/12/2018 00:15 → 31/12/2018 00:00"
    assert fmt(1234.5, "kWh") == "1 234,50 kWh"
    assert fmt(-0.5, "kWh / 15 min", 1) == "-0,5 kWh / 15 min"


# --- Cache des appels ----------------------------------------------------------


def test_api_calls_are_cached_per_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un même appel n'interroge l'API qu'une fois pendant sa durée de validité."""
    import services

    calls = []

    def fake_health(self: ApiClient) -> dict:
        calls.append(1)
        return {"status": "ok", "model_loaded": True}

    monkeypatch.setattr(ApiClient, "health", fake_health)
    monkeypatch.setattr(services.st, "session_state", {})
    assert services.call("health").ok
    assert services.call("health").ok
    assert len(calls) == 1
    services.clear()
    services.call("health")
    assert len(calls) == 2


def test_api_failure_is_cached_as_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """API injoignable : résultat d'erreur (message français), sans exception."""
    import services

    monkeypatch.setenv("API_URL", DOWN_URL)
    monkeypatch.setattr(services.st, "session_state", {})
    result = services.call("health")
    assert not result.ok
    assert "injoignable" in result.error


# --- Page Accueil --------------------------------------------------------------


def _app(monkeypatch: pytest.MonkeyPatch, url: str = DOWN_URL) -> AppTest:
    """Application de test pointant vers l'adresse donnée."""
    monkeypatch.setenv("API_URL", url)
    return AppTest.from_file(str(APP), default_timeout=60)


def _mock_api(monkeypatch: pytest.MonkeyPatch, prediction: float) -> list:
    """Simule une API en ligne ; renvoie la liste des observations reçues."""
    received: list = []

    def fake_predict(self: ApiClient, observations: list) -> dict:
        received.append(observations)
        return {
            "timestamp": observations[-1]["timestamp"],
            "target_timestamp": "2018-12-31T01:00:00",
            "prediction_kwh": prediction,
            "model_name": "xgboost",
            "model_version": "5",
        }

    monkeypatch.setattr(ApiClient, "predict", fake_predict)
    monkeypatch.setattr(ApiClient, "model_info", lambda self: MODEL_INFO)
    monkeypatch.setattr(
        ApiClient, "health", lambda self: {"status": "ok", "model_loaded": True}
    )
    return received


def test_home_shows_real_values_and_forecast(
    monkeypatch: pytest.MonkeyPatch, example: pd.DataFrame
) -> None:
    """Accueil : réel du CSV, prévision de l'API, variation et pic."""
    received = _mock_api(monkeypatch, prediction=6.0)
    app = _app(monkeypatch)
    app.run()
    assert not app.exception
    now, top = latest_reading(example), peak(example, 24)
    values = {m.label: m for m in app.main.metric}
    assert values["Consommation actuelle"].value == fmt(now.value, "kWh / 15 min")
    assert values["Prévue à 01:00"].value == "6,00 kWh / 15 min"
    expected = variation(now.value, 6.0)
    assert values["Variation prévue"].value.endswith("kWh")
    if expected.delta_pct is not None:
        assert values["Variation prévue"].delta == f"{expected.delta_pct:+.0f} %"
    assert values["Pic des dernières 24 h"].value == fmt(top.value, "kWh / 15 min")
    # Seules les 97 dernières mesures (requises par le modèle) sont envoyées.
    assert len(received[0]) == 97
    assert received[0][-1]["timestamp"] == "2018-12-31T00:00:00"
    assert "API en ligne · modèle xgboost v5" in app.main.success[0].value
    assert any("API en ligne" in m.value for m in app.sidebar.markdown)


def test_home_when_api_is_down_keeps_real_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """API arrêtée : réel visible, prévision « Indisponible », message clair."""
    app = _app(monkeypatch)
    app.run()
    assert not app.exception
    values = {m.label: m.value for m in app.main.metric}
    assert values["Prévision à 1 h"] == "Indisponible"
    assert values["Variation prévue"] == "Indisponible"
    assert values["Consommation actuelle"].endswith("kWh / 15 min")
    assert any("injoignable" in e.value for e in app.main.error)


def test_home_without_uploaded_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mode « Importer » sans fichier : invitation claire, aucune carte."""
    _mock_api(monkeypatch, prediction=6.0)
    app = _app(monkeypatch)
    app.run()
    app.sidebar.radio[0].set_value("Importer un fichier CSV").run()
    assert not app.exception
    assert "Importez un fichier CSV" in app.main.info[0].value
    assert not app.main.metric


def test_sidebar_badge_when_api_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """Le menu latéral signale une API injoignable."""
    app = _app(monkeypatch)
    app.run()
    assert any("API injoignable" in m.value for m in app.sidebar.markdown)
