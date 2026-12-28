"""Page « Accueil » : la situation en un coup d'œil."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import charts
import services
from analyses import last_hours, latest_reading, peak, period_label, variation
from mesures import to_observations
from ui import fmt, kpi, require_measurements

UNIT = "kWh / 15 min"
MAX_SENT = 2_000  # limite de l'API par requête

st.title("Tableau de bord énergie")
measurements = require_measurements()
st.caption(
    f"Données : {period_label(measurements)} · "
    f"{fmt(len(measurements), 'mesures', 0)} au pas de 15 min"
)

now = latest_reading(measurements)
top = peak(measurements, hours=24)

# Prévision : uniquement l'API. On n'envoie que les mesures nécessaires.
info = services.call("model_info")
needed = info.data["required_observations"] if info.ok else MAX_SENT
forecast = services.call(
    "predict", to_observations(measurements.tail(min(needed, MAX_SENT)))
)

cards = st.columns(4)
kpi(
    cards[0],
    "Consommation actuelle",
    fmt(now.value, UNIT),
    f"Réel · mesure du {now.timestamp:%d/%m à %H:%M}",
)
if forecast.ok:
    target = pd.Timestamp(forecast.data["target_timestamp"])
    value = float(forecast.data["prediction_kwh"])
    change = variation(now.value, value)
    kpi(
        cards[1],
        f"Prévue à {target:%H:%M}",
        fmt(value, UNIT),
        f"Prévision de l'API · modèle {forecast.data['model_name']} "
        f"v{forecast.data['model_version']}",
    )
    kpi(
        cards[2],
        "Variation prévue",
        ("+" if change.delta_kwh >= 0 else "") + fmt(change.delta_kwh, "kWh"),
        (
            "Prévision comparée à la dernière mesure"
            if change.delta_pct is not None
            else "% non calculé : consommation actuelle quasi nulle"
        ),
        delta=None if change.delta_pct is None else f"{change.delta_pct:+.0f} %",
        delta_color="inverse",  # une hausse de consommation s'affiche en rouge
    )
else:
    target, value = None, None
    kpi(cards[1], "Prévision à 1 h", "Indisponible", "L'API n'a pas répondu")
    kpi(cards[2], "Variation prévue", "Indisponible", "Nécessite la prévision")
kpi(
    cards[3],
    "Pic des dernières 24 h",
    fmt(top.value, UNIT),
    f"Réel · le {top.timestamp:%d/%m à %H:%M}",
)

if not forecast.ok:
    st.error(forecast.error)

with st.container(border=True):
    st.markdown("**Dernières 24 heures et prévision à 1 h**")
    st.plotly_chart(
        charts.recent_with_forecast(last_hours(measurements, 24), target, value),
        width="stretch",
        config=charts.PLOTLY_CONFIG,
    )

health = services.call("health")
if health.ok and health.data.get("model_loaded") and info.ok:
    st.success(
        f"API en ligne · modèle {info.data['model_name']} "
        f"v{info.data['model_version']} · horizon {info.data['horizon_minutes']} min",
        icon=":material/check_circle:",
    )
elif health.ok:
    st.warning(
        "API en ligne, mais aucun modèle n'est chargé : prévisions indisponibles.",
        icon=":material/warning:",
    )
