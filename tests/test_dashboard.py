"""Tests du tableau de bord v2 : calculs, cache des appels et page Accueil.

Aucune vraie API : réponses simulées, ou API volontairement injoignable.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import services
from analyses import (
    ALERT,
    Tariff,
    actual_vs_predicted,
    ATTENTION,
    MIN_BASE_FOR_PERCENT,
    NORMAL,
    alert_level,
    complete_days,
    costliest_hours,
    costs,
    daily_costs,
    daily_energy,
    day_comparison,
    default_threshold,
    describe_feature,
    emissions_tonnes,
    energy_vs_previous,
    errors_by_hour,
    exceedances,
    last_hours,
    largest_gaps,
    latest_reading,
    load_type_shares,
    night_base,
    peak,
    period_label,
    recent_accuracy,
    to_export,
    usual_peak_hour,
    variation,
    week_profiles,
    week_split,
    weekday_hour_heatmap,
)
from api_client import ApiClient
from components import Card, card_html, friendly_error
from mesures import DASHBOARD_EXAMPLE_CSV, LOAD_TYPE, read_measurements, to_observations
from ui import fmt, number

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
    assert period_label(example) == "22/11/2018 11:15 → 20/12/2018 11:00"
    assert fmt(1234.5, "kWh") == "1\u202f234,50 kWh"
    assert fmt(-0.5, "kWh / 15 min", 1) == "−0,5 kWh / 15 min"
    assert number(14, 0, sign=True) == "+14"


# --- Cache des appels ----------------------------------------------------------


def test_api_calls_are_cached_per_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un même appel n'interroge l'API qu'une fois pendant sa durée de validité."""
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
    monkeypatch.setenv("API_URL", DOWN_URL)
    monkeypatch.setattr(services.st, "session_state", {})
    result = services.call("health")
    assert not result.ok
    assert "injoignable" in result.error
    assert result.status_code is None


# --- Constats ------------------------------------------------------------------


def test_energy_compared_with_previous_window() -> None:
    """Énergie des 24 dernières heures contre les 24 précédentes."""
    data = _measures([1.0] * 96 + [2.0] * 96)
    comparison = energy_vs_previous(data, hours=24)
    assert comparison.current_kwh == pytest.approx(192.0)
    assert comparison.previous_kwh == pytest.approx(96.0)
    assert comparison.change_pct == pytest.approx(100.0)
    # Historique trop court : pas de comparaison inventée.
    assert energy_vs_previous(_measures([1.0] * 120)).change_pct is None


def test_recent_accuracy_only_on_known_actuals() -> None:
    """Écart moyen calculé uniquement là où le réel est connu."""
    data = _measures([10.0, 20.0, 30.0])
    forecasts = pd.DataFrame(
        {
            "target_timestamp": data["timestamp"].tolist()
            + [data["timestamp"].iloc[-1] + pd.Timedelta(minutes=15)],
            "prediction_kwh": [12.0, 18.0, 30.0, 99.0],
        }
    )
    accuracy = recent_accuracy(data, forecasts)
    assert accuracy.points == 3
    assert accuracy.mae_kwh == pytest.approx(4 / 3)
    assert recent_accuracy(data, services.EMPTY_FORECASTS) is None


def test_usual_peak_hour_uses_full_weekdays() -> None:
    """Heure de pointe sur les jours de semaine complets ; rien sinon."""
    # 2018-01-01 est un lundi : pic à 10 h (intervalles 10:00-11:00).
    stamps = pd.date_range("2018-01-01 00:15", periods=96, freq="15min")
    values = [
        50.0 if 10 <= (t - pd.Timedelta(minutes=15)).hour < 11 else 1.0 for t in stamps
    ]
    usual = usual_peak_hour(pd.DataFrame({"timestamp": stamps, "usage_kwh": values}))
    assert (usual.hour, usual.mean_kwh, usual.days) == (10, 50.0, 1)
    assert usual_peak_hour(_measures([1.0] * 50)) is None


def test_daily_energy_flags_partial_days() -> None:
    """Énergie par jour ; le jour incomplet est signalé."""
    days = daily_energy(_measures([1.0] * 100), days=7)
    assert days["energy_kwh"].tolist() == [96.0, 4.0]
    assert days["complete"].tolist() == [True, False]
    assert days["label"].iloc[0] == "lun.<br>01/01"


# --- Seuil d'alerte ------------------------------------------------------------


def test_alert_levels_around_threshold() -> None:
    """Normal sous 80 % du seuil, Attention ensuite, Alerte au seuil."""
    assert alert_level(79.0, 100.0) == NORMAL
    assert alert_level(80.0, 100.0) == ATTENTION
    assert alert_level(99.9, 100.0) == ATTENTION
    assert alert_level(100.0, 100.0) == ALERT


def test_default_threshold_is_rounded_percentile(example: pd.DataFrame) -> None:
    """Seuil proposé : 90e centile arrondi aux 5 kWh supérieurs."""
    threshold = default_threshold(example)
    assert threshold % 5 == 0
    assert threshold >= example["usage_kwh"].quantile(0.9)
    assert threshold - 5 < example["usage_kwh"].quantile(0.9)
    assert default_threshold(_measures([0.0] * 10)) == 5.0


def test_exceedances_compare_forecasts_and_actuals() -> None:
    """Dépassements réels, anticipés et fausses alertes."""
    data = _measures([10.0, 50.0, 60.0, 5.0])
    forecasts = pd.DataFrame(
        {
            "target_timestamp": data["timestamp"],
            "prediction_kwh": [45.0, 55.0, 20.0, 1.0],
        }
    )
    counts = exceedances(data, forecasts, threshold=40.0)
    assert (counts.actual, counts.anticipated) == (2, 1)
    assert (counts.false_alarms, counts.compared) == (1, 4)
    assert exceedances(data, services.EMPTY_FORECASTS, 40.0).compared == 0


# --- Lots et horizon -----------------------------------------------------------


@pytest.mark.parametrize("n", [0, 96, 97, 2000, 2001, 2688, 5000])
def test_batches_cover_every_instant_once(n: int) -> None:
    """Lots de 2 000 mesures maximum : chaque instant prévu une seule fois."""
    batches = services.plan_batches(n, required=97)
    predicted = [i for b in batches for i in range(b.start + 96, b.end)]
    assert predicted == list(range(96, n))
    assert all(b.end - b.start <= services.MAX_OBSERVATIONS for b in batches)


def test_batches_reject_impossible_size() -> None:
    """Un lot plus petit que le passé requis est refusé."""
    with pytest.raises(ValueError):
        services.plan_batches(10, required=5, max_obs=4)


def test_horizon_label_comes_from_minutes() -> None:
    """Horizon affiché d'après la valeur lue, jamais deviné."""
    assert services.horizon_label(60) == "1 h"
    assert services.horizon_label(15) == "15 min"
    assert services.horizon_label(None) is None
    assert services.horizon_label(0) is None


def test_forecasts_are_concatenated_across_batches(
    monkeypatch: pytest.MonkeyPatch, example: pd.DataFrame
) -> None:
    """4 semaines : 2 requêtes, prévisions continues sans doublon."""
    received = _mock_api(monkeypatch, prediction=6.0)
    monkeypatch.setattr(services.st, "session_state", {})
    result = services.forecasts(example, required=97)
    assert result.ok
    assert [len(r) for r in received] == [2000, 2688 - 1904]
    assert len(result.frame) == len(example) - 96
    assert result.frame["timestamp"].is_unique
    assert result.frame["timestamp"].iloc[0] == example["timestamp"].iloc[96]


# --- Composants ----------------------------------------------------------------


def test_card_html_escapes_text() -> None:
    """Le texte des cartes est échappé (pas d'HTML injecté depuis un CSV)."""
    rendered = card_html(Card("<b>x</b>", "1,00", "kWh", "note"))
    assert "&lt;b&gt;x&lt;/b&gt;" in rendered
    assert '<span class="sw-unit">kWh</span>' in rendered


def test_friendly_errors_have_no_technical_terms() -> None:
    """Messages du tableau de bord sans jargon (API, JSON, routes)."""
    messages = [
        friendly_error("x", None),
        friendly_error("x", 503),
        friendly_error("Mesures refusées par l'API : ligne 3", 422),
        friendly_error("x", 500),
    ]
    for message in messages:
        assert (
            "API" not in message and "JSON" not in message and "/predict" not in message
        )
    assert messages[2].endswith("ligne 3")


# --- Page Accueil --------------------------------------------------------------


def _app(monkeypatch: pytest.MonkeyPatch, url: str = DOWN_URL) -> AppTest:
    """Application de test pointant vers l'adresse donnée."""
    monkeypatch.setenv("API_URL", url)
    return AppTest.from_file(str(APP), default_timeout=60)


def _mock_api(monkeypatch: pytest.MonkeyPatch, prediction: float) -> list:
    """Simule un service en ligne (prévision constante) ; renvoie les envois."""
    received: list = []

    def fake_batch(self: ApiClient, observations: list) -> dict:
        received.append(observations)
        stamps = pd.to_datetime([o["timestamp"] for o in observations[96:]])
        return {
            "model_name": "xgboost",
            "model_version": "5",
            "n_predictions": len(stamps),
            "predictions": [
                {
                    "timestamp": t.isoformat(),
                    "target_timestamp": (t + pd.Timedelta(hours=1)).isoformat(),
                    "prediction_kwh": prediction,
                }
                for t in stamps
            ],
        }

    monkeypatch.setattr(ApiClient, "predict_batch", fake_batch)
    monkeypatch.setattr(ApiClient, "model_info", lambda self: MODEL_INFO)
    monkeypatch.setattr(
        ApiClient, "health", lambda self: {"status": "ok", "model_loaded": True}
    )
    return received


def _cards(app: AppTest) -> dict[str, str]:
    """Cartes affichées : intitulé → HTML de la carte."""
    cards = {}
    for block in app.main.markdown:
        match = re.search(r'sw-card-label">([^<]+)<', block.value)
        if match:
            cards[html.unescape(match.group(1))] = block.value
    return cards


def _value(card: str) -> str:
    """Valeur principale d'une carte."""
    return html.unescape(re.search(r'sw-card-value">([^<]+)<', card).group(1))


def test_home_shows_real_values_and_forecast(
    monkeypatch: pytest.MonkeyPatch, example: pd.DataFrame
) -> None:
    """Accueil : réel du CSV, prévision du service, variation, pic et constats."""
    received = _mock_api(monkeypatch, prediction=6.0)
    app = _app(monkeypatch)
    app.run()
    assert not app.exception
    cards = _cards(app)
    now, top = latest_reading(example), peak(example, 24)
    assert _value(cards["Consommation actuelle"]) == number(now.value)
    assert _value(cards["Prévision à 1 h"]) == "6,00"
    assert "Pour 12:00 le 20/12" in cards["Prévision à 1 h"]
    expected = variation(now.value, 6.0)
    assert (
        _value(cards["Variation prévue"])
        == f"{number(expected.delta_pct, 0, sign=True)} %"
    )
    assert _value(cards["Pic sur 24 h"]) == number(top.value)
    # Une seule requête : passé requis (97) + 24 h + horizon (4) - 1 mesures.
    assert [len(r) for r in received] == [96 + 4 + 97 - 1]
    assert received[0][-1]["timestamp"] == "2018-12-20T11:00:00"
    banner = next(m.value for m in app.main.markdown if 'class="sw-banner"' in m.value)
    assert "22/11/2018 11:15 → 20/12/2018 11:00" in banner
    assert "horizon 1 h" in banner
    facts = next(m.value for m in app.main.markdown if 'class="sw-fact"' in m.value)
    assert "3\u202f484 kWh" in facts and "96 points comparés" in facts
    assert not app.main.warning


def test_home_when_service_is_down_keeps_real_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Service arrêté : réel visible, prévision « — », message sans jargon."""
    app = _app(monkeypatch)
    app.run()
    assert not app.exception
    cards = _cards(app)
    assert _value(cards["Prévision"]) == "—"
    assert _value(cards["Variation prévue"]) == "—"
    assert _value(cards["Consommation actuelle"]) != "—"
    assert "ne répond pas" in app.main.warning[0].value
    assert "API" not in app.main.warning[0].value
    assert any("Prévision indisponible" in m.value for m in app.sidebar.markdown)


def test_home_without_uploaded_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mode « Importer » sans fichier : invitation claire, aucune carte."""
    _mock_api(monkeypatch, prediction=6.0)
    app = _app(monkeypatch)
    app.run()
    app.sidebar.radio[0].set_value("Importer un fichier CSV").run()
    assert not app.exception
    assert "Importez un fichier CSV" in app.main.info[0].value
    assert not _cards(app)


# --- Page Prévision ------------------------------------------------------------


def test_forecast_page_shows_level_and_threshold(
    monkeypatch: pytest.MonkeyPatch, example: pd.DataFrame
) -> None:
    """Prévision : niveau selon le seuil réglable, 7 jours + heure à venir."""
    received = _mock_api(monkeypatch, prediction=60.0)
    app = _app(monkeypatch)
    app.run()
    app.switch_page("views/prevision.py").run()
    assert not app.exception
    threshold = default_threshold(example)
    assert app.slider[0].value == threshold
    cards = _cards(app)
    assert _value(cards["Prévision à 1 h"]) == "60,00"
    assert _value(cards["Statut"]) == alert_level(60.0, threshold)
    # 7 jours + horizon (4) + passé requis (97) - 1 mesures : une requête.
    assert len(received[-1]) == 7 * 96 + 4 + 97 - 1  # après celle de l'Accueil
    assert len([m for m in app.main.markdown if 'class="sw-row"' in m.value]) == 1

    app.slider[0].set_value(55.0).run()
    cards = _cards(app)
    assert _value(cards["Statut"]) == "Alerte"
    assert "Dépassement prévu" in cards
    assert _value(cards["Dépassement prévu"]) == "5,00"


def test_forecast_page_when_service_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """Service arrêté : « — », message simple, dépassements réels visibles."""
    app = _app(monkeypatch)
    app.run()
    app.switch_page("views/prevision.py").run()
    assert not app.exception
    cards = _cards(app)
    assert _value(cards["Statut"]) == "—"
    assert "ne répond pas" in app.main.warning[0].value
    facts = next(m.value for m in app.main.markdown if 'class="sw-fact"' in m.value)
    assert "quarts d&#x27;heure au-dessus" in facts
    assert "Donnée insuffisante" in facts


# --- Page Journée --------------------------------------------------------------


def _day_frame() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deux jours complets et des prévisions pour une partie du second."""
    data = _measures([float(i % 96) for i in range(192)])
    second = data["timestamp"].iloc[96:]
    forecasts = pd.DataFrame(
        {
            "target_timestamp": second.iloc[:10].to_numpy(),
            "prediction_kwh": [float(i) + (5.0 if i == 3 else 1.0) for i in range(10)],
        }
    )
    return data, forecasts


def test_day_comparison_errors_and_gaps() -> None:
    """Réel/prévu du jour, erreurs par heure et plus gros écarts."""
    data, forecasts = _day_frame()
    days = complete_days(data)
    assert days == [pd.Timestamp("2018-01-01"), pd.Timestamp("2018-01-02")]
    comparison = day_comparison(data, forecasts, days[1])
    assert len(comparison) == 96
    assert comparison["prevu"].notna().sum() == 10
    assert comparison["ecart"].iloc[0] == pytest.approx(1.0)
    hourly = errors_by_hour(comparison)
    assert hourly["hour"].tolist() == [0, 1, 2]
    assert hourly["mae"].iloc[0] == pytest.approx(2.0)  # (1 + 1 + 1 + 5) / 4
    gaps = largest_gaps(comparison, count=2)
    assert gaps["ecart"].tolist() == [5.0, 1.0]


def test_export_is_spreadsheet_friendly() -> None:
    """CSV français : « ; », virgule décimale, BOM pour Excel."""
    data, forecasts = _day_frame()
    comparison = day_comparison(data, forecasts, pd.Timestamp("2018-01-02"))
    text = to_export(comparison).decode("utf-8-sig").splitlines()
    assert text[0] == "horodatage;reel_kwh;prevu_kwh;ecart_kwh"
    assert text[1] == "2018-01-02 00:15;0,000;1,000;1,000"
    assert text[-1].endswith(";;")  # pas de prévision : cellules vides


def test_targeted_forecasts_send_only_needed_measurements(
    monkeypatch: pytest.MonkeyPatch, example: pd.DataFrame
) -> None:
    """Une journée : passé requis + horizon avant le jour, rien après."""
    received = _mock_api(monkeypatch, prediction=1.0)
    monkeypatch.setattr(services.st, "session_state", {})
    result = services.forecasts_for_targets(example, 500, 595, 97, 4)
    assert len(received[0]) == 96 + 96
    assert result.frame["target_timestamp"].iloc[0] == example["timestamp"].iloc[500]
    assert result.frame["target_timestamp"].iloc[-1] == example["timestamp"].iloc[595]
    # Pas assez de passé : aucune requête.
    assert services.forecasts_for_targets(example, 0, 10, 97, 4).frame.empty


def test_day_page_compares_forecast_and_actual(
    monkeypatch: pytest.MonkeyPatch, example: pd.DataFrame
) -> None:
    """Journée : dernier jour complet par défaut, MAE/RMSE, couverture partielle."""
    received = _mock_api(monkeypatch, prediction=60.0)
    app = _app(monkeypatch)
    app.run()
    app.switch_page("views/journee.py").run()
    assert not app.exception
    days = complete_days(example)
    assert app.selectbox[0].value == days[-1]
    comparison = day_comparison(example, services.EMPTY_FORECASTS, days[-1])
    cards = _cards(app)
    assert _value(cards["Énergie réelle"]) == number(comparison["reel"].sum(), 0)
    mae = (comparison["reel"] - 60.0).abs().mean()
    assert _value(cards["Erreur moyenne (MAE)"]) == number(mae)
    assert len(received[-1]) == 96 + 96
    table = next(m.value for m in app.main.markdown if 'class="sw-table"' in m.value)
    assert table.count("<tr>") == 6  # en-tête + 5 écarts

    # Premier jour : pas assez de passé pour tout prévoir.
    app.selectbox[0].set_value(days[0]).run()
    assert not app.exception
    # 22/11 : 52 mesures ; prévisions à partir de la position 96 + 4.
    assert "48/96 prévus" in _cards(app)["Énergie prévue"]


def test_day_page_when_service_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """Service arrêté : réel du jour affiché, erreurs « — », pas de jargon."""
    app = _app(monkeypatch)
    app.run()
    app.switch_page("views/journee.py").run()
    assert not app.exception
    cards = _cards(app)
    assert _value(cards["Énergie réelle"]) != "—"
    assert _value(cards["Erreur moyenne (MAE)"]) == "—"
    assert "ne répond pas" in app.main.warning[0].value


# --- Page Analyse --------------------------------------------------------------


def _two_days(monday: float, sunday: float) -> pd.DataFrame:
    """Un lundi et un dimanche complets à consommation constante."""
    frame = pd.concat(
        [
            _measures([monday] * 96),  # 2018-01-01 : lundi
            _measures([sunday] * 96).assign(
                timestamp=lambda d: d["timestamp"] + pd.Timedelta(days=6)
            ),
        ],
        ignore_index=True,
    )
    return frame


def test_heatmap_and_week_split() -> None:
    """Énergie par heure et jour de semaine ; moyenne ouvré / week-end."""
    data = _two_days(monday=2.0, sunday=1.0)
    table = weekday_hour_heatmap(data)
    assert table.shape == (7, 24)
    assert table.loc[0, 9] == pytest.approx(8.0)  # 4 quarts d'heure x 2 kWh
    assert table.loc[6, 9] == pytest.approx(4.0)
    assert table.loc[2].isna().all()  # aucun mercredi
    split = week_split(data)
    assert (split.weekday_kwh, split.weekend_kwh) == (192.0, 96.0)
    assert (split.weekday_days, split.weekend_days) == (1, 1)
    profiles = week_profiles(data)
    assert profiles["semaine"].tolist() == [2.0] * 24
    assert profiles["weekend"].tolist() == [1.0] * 24
    assert night_base(data) == pytest.approx(1.5)


def test_partial_days_are_ignored() -> None:
    """Jours incomplets exclus ; aucune moyenne inventée."""
    data = _measures([5.0] * 50)
    assert week_split(data).weekday_kwh is None
    assert night_base(data) is None
    assert weekday_hour_heatmap(data).isna().all().all()


def test_load_type_shares(example: pd.DataFrame) -> None:
    """Parts du temps et de l'énergie ; absentes sans la colonne."""
    shares = load_type_shares(example)
    assert shares["label"].tolist() == [
        "Charge légère",
        "Charge moyenne",
        "Charge maximale",
    ]
    assert shares["time_share"].sum() == pytest.approx(100.0)
    assert shares["energy_share"].sum() == pytest.approx(100.0)
    assert load_type_shares(example.drop(columns=LOAD_TYPE)) is None


def test_analysis_page_needs_no_forecast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Analyse : chiffres réels même service arrêté, aucun avertissement."""
    app = _app(monkeypatch)
    app.run()
    app.switch_page("views/analyse.py").run()
    assert not app.exception
    cards = _cards(app)
    assert _value(cards["Jour ouvré moyen"]) == "3\u202f146"
    assert _value(cards["Jour de week-end moyen"]) == "766"
    assert "−76 %" in cards["Jour de week-end moyen"]
    assert not app.main.warning
    assert len(app.main.get("plotly_chart")) == 3


# --- Page Coût et CO2 ----------------------------------------------------------


def test_costs_follow_tariff_hours() -> None:
    """Prix des heures pleines entre début (inclus) et fin (exclue)."""
    data = _measures([1.0] * 96)  # une journée à 1 kWh par quart d'heure
    tariff = Tariff(peak_price=2.0, offpeak_price=1.0, peak_start=8, peak_end=20)
    detail = costs(data, tariff)
    # 00:15 couvre 00:00-00:15 (creuse) ; 08:15 couvre 08:00-08:15 (pleine).
    assert detail["cost"].iloc[0] == 1.0
    assert detail.loc[
        detail["timestamp"] == pd.Timestamp("2018-01-01 08:15"), "peak"
    ].all()
    assert (
        detail.loc[
            detail["timestamp"] == pd.Timestamp("2018-01-01 08:00"), "cost"
        ].item()
        == 1.0
    )
    days = daily_costs(data, tariff)
    assert days["peak_cost"].item() == pytest.approx(12 * 4 * 2.0)
    assert days["offpeak_cost"].item() == pytest.approx(12 * 4 * 1.0)
    assert days["complete"].item()


def test_costliest_hours_and_emissions() -> None:
    """Heures les plus chères en moyenne ; CO2 = énergie x facteur."""
    values = [10.0 if 9 <= ((i + 1) * 15 - 15) // 60 < 10 else 1.0 for i in range(96)]
    tariff = Tariff(1.0, 1.0, 0, 0)
    top = costliest_hours(_measures(values), tariff, count=2)
    assert top["hour"].tolist()[0] == 9
    assert top["kwh"].iloc[0] == pytest.approx(40.0)
    assert not top["peak"].any()  # plage vide : tout en heures creuses
    assert emissions_tonnes(2000.0, 0.5) == pytest.approx(1.0)


def test_cost_page_uses_user_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Coût et CO2 : calculs suivant les saisies, mention « estimation »."""
    app = _app(monkeypatch)
    app.run()
    app.switch_page("views/cout.py").run()
    assert not app.exception
    cards = _cards(app)
    assert "estimation" in cards["Coût estimé sur la période"]
    before = _value(cards["Coût estimé sur la période"])
    # Doubler les deux prix double le coût ; le CO2 ne change pas.
    co2 = _value(cards["CO2 estimé"])
    app.number_input(key="cost_peak_price").set_value(0.40).run()
    app.number_input(key="cost_offpeak_price").set_value(0.24).run()
    cards = _cards(app)
    after = float(_value(cards["Coût estimé sur la période"]).replace("\u202f", ""))
    assert after == pytest.approx(2 * float(before.replace("\u202f", "")), abs=1)
    assert _value(cards["CO2 estimé"]) == co2
    app.selectbox(key="cost_currency").set_value("DT").run()
    assert "DT" in _cards(app)["Coût estimé sur la période"]
    assert not app.main.warning


# --- Page Modèle et règles communes --------------------------------------------

DASHBOARD_PAGES = [
    "views/accueil.py",
    "views/prevision.py",
    "views/journee.py",
    "views/analyse.py",
    "views/cout.py",
]
TECHNICAL_TERMS = ("API", "JSON", "/predict", "/health", "/model-info", "uvicorn")


def test_feature_descriptions_are_plain_french() -> None:
    """Variables expliquées simplement ; retards traduits en durée."""
    assert describe_feature("lag_96") == "Consommation 24 h avant la dernière mesure"
    assert describe_feature("lag_1") == "Consommation 15 min avant la dernière mesure"
    assert describe_feature("NSM_target") == "Heure de l'instant prévu"
    assert describe_feature("inconnue") == "inconnue"


def test_actual_vs_predicted_keeps_known_actuals() -> None:
    """Seuls les instants prévus dont le réel est connu sont comparés."""
    data = _measures([1.0, 2.0])
    forecasts = pd.DataFrame(
        {
            "timestamp": data["timestamp"],  # comme les prévisions de l'API
            "target_timestamp": [
                data["timestamp"].iloc[1],
                data["timestamp"].iloc[1] + pd.Timedelta(minutes=15),
            ],
            "prediction_kwh": [2.5, 9.0],
        }
    )
    pairs = actual_vs_predicted(data, forecasts)
    assert pairs[["reel", "prevu"]].values.tolist() == [[2.0, 2.5]]


def test_model_page_shows_scores_and_live_error(
    monkeypatch: pytest.MonkeyPatch, example: pd.DataFrame
) -> None:
    """Modèle : version, scores de validation lus, erreur sur les données."""
    received = _mock_api(monkeypatch, prediction=60.0)
    app = _app(monkeypatch)
    app.run()
    app.switch_page("views/modele.py").run()
    assert not app.exception
    cards = _cards(app)
    assert _value(cards["Modèle en service"]) == "xgboost"
    assert "v5" in cards["Modèle en service"]
    assert _value(cards["Erreur moyenne (validation)"]) == "6,59"
    pairs = example["usage_kwh"].iloc[100:]  # prévisions dès la position 96 + 4
    assert _value(cards["Erreur sur vos données"]) == number(
        (pairs - 60.0).abs().mean()
    )
    assert [len(r) for r in received[-2:]] == [2000, 2688 - 1904]
    tables = [m.value for m in app.main.markdown if "sw-table" in m.value]
    assert any("Usage_kWh" in t and "dernier quart d" in t for t in tables)
    assert any("/predict/batch" in t for t in tables)  # technique autorisé ici


def test_model_page_shows_full_error_when_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Modèle, service arrêté : message technique complet, cartes « — »."""
    app = _app(monkeypatch)
    app.run()
    app.switch_page("views/modele.py").run()
    assert not app.exception
    assert "injoignable" in app.main.error[0].value
    assert _value(_cards(app)["Modèle en service"]) == "—"


@pytest.mark.parametrize("page", DASHBOARD_PAGES)
@pytest.mark.parametrize("online", [True, False], ids=["en_ligne", "arrete"])
def test_dashboard_pages_have_no_technical_terms(
    monkeypatch: pytest.MonkeyPatch, page: str, online: bool
) -> None:
    """Hors page Modèle : aucun terme technique, service en ligne ou non."""
    if online:
        _mock_api(monkeypatch, prediction=60.0)
    app = _app(monkeypatch)
    app.run()
    app.switch_page(page).run()
    assert not app.exception
    texts = [m.value for m in app.main.markdown if "<style>" not in m.value]
    texts += [w.value for w in app.main.warning] + [e.value for e in app.main.error]
    texts += [i.value for i in app.main.info]
    for text in texts:
        for term in TECHNICAL_TERMS:
            assert term not in text, f"{page} : « {term} » dans {text[:80]}"
