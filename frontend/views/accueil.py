"""Page « Accueil » : la situation de l'usine en un coup d'œil.

Toutes les prévisions viennent du service de prévision ; les autres chiffres
sont calculés sur les mesures réelles.
"""

from __future__ import annotations

import streamlit as st

import charts
import components
import services
import style
from analyses import (
    daily_energy,
    energy_vs_previous,
    last_hours,
    latest_reading,
    peak,
    recent_accuracy,
    usual_peak_hour,
    variation,
)
from components import NO_DATA, Card, Fact
from ui import number, require_measurements

UNIT = "kWh / 15 min"
WINDOW_STEPS = 96  # 24 h au pas de 15 min

measurements = require_measurements()
state = services.service_state()
components.banner("Accueil", measurements, state.online, state.horizon)

now = latest_reading(measurements)
top = peak(measurements, hours=24)

# Prévisions dont l'instant prévu couvre les dernières 24 h et l'heure à venir :
# on n'envoie que les mesures nécessaires (passé requis + fenêtre + horizon).
forecast = None
if state.online and state.required:
    horizon_steps = int(state.info.data["horizon_minutes"]) // 15
    sent = WINDOW_STEPS + horizon_steps + state.required - 1
    with st.spinner("Calcul des prévisions…"):
        forecast = services.forecasts(measurements.tail(sent), state.required)

latest = None
if forecast is not None and forecast.ok and not forecast.frame.empty:
    latest = forecast.frame.iloc[-1]

title_horizon = f"Prévision à {state.horizon}" if state.horizon else "Prévision"
if latest is not None:
    change = variation(now.value, float(latest["prediction_kwh"]))
    forecast_card = Card(
        title_horizon,
        number(float(latest["prediction_kwh"])),
        UNIT,
        f"Pour {latest['target_timestamp']:%H:%M} le "
        f"{latest['target_timestamp']:%d/%m}",
        accent=style.FORECAST,
    )
    trend = "hausse" if change.delta_kwh > 0 else "baisse"
    change_card = Card(
        "Variation prévue",
        (
            f"{number(change.delta_pct, 0, sign=True)} %"
            if change.delta_pct is not None
            else number(change.delta_kwh, sign=True)
        ),
        "" if change.delta_pct is not None else "kWh",
        (
            f"{number(change.delta_kwh, sign=True)} kWh · {trend}"
            if change.delta_pct is not None
            else "% non calculé : consommation actuelle quasi nulle"
        ),
        accent=style.FORECAST,
    )
else:
    forecast_card = Card(
        title_horizon, NO_DATA, foot="Prévision indisponible", accent=style.ALERT
    )
    change_card = Card(
        "Variation prévue", NO_DATA, foot="Nécessite la prévision", accent=style.ALERT
    )

components.cards(
    [
        Card(
            "Consommation actuelle",
            number(now.value),
            UNIT,
            f"Réel · à {now.timestamp:%H:%M} le {now.timestamp:%d/%m}",
            accent=style.ACTUAL,
        ),
        forecast_card,
        change_card,
        Card(
            "Pic sur 24 h",
            number(top.value),
            UNIT,
            f"Réel · à {top.timestamp:%H:%M} le {top.timestamp:%d/%m}",
            accent=style.ACTUAL,
        ),
    ]
)

if forecast is not None and not forecast.ok:
    st.warning(
        components.friendly_error(forecast.error.error, forecast.error.status_code),
        icon=":material/warning:",
    )
elif not state.online:
    st.warning(
        (
            components.friendly_error(state.info.error, state.info.status_code)
            if not state.info.ok
            else "Le service de prévision est démarré, mais aucun modèle n'est chargé."
        ),
        icon=":material/warning:",
    )

st.write("")
frame = forecast.frame if forecast is not None else services.EMPTY_FORECASTS
window = last_hours(measurements, 24)
with st.container(border=True):
    st.markdown("### Dernières 24 heures")
    st.plotly_chart(
        charts.day_with_forecast(
            window,
            frame[frame["target_timestamp"] > window["timestamp"].iloc[0]],
            state.horizon,
        ),
        width="stretch",
        config=charts.PLOTLY_CONFIG,
    )

left, right = st.columns(2)
with left.container(border=True, height="stretch"):
    st.markdown("### Constats")
    comparison = energy_vs_previous(measurements, hours=24)
    if comparison.change_pct is not None:
        energy_text = (
            f"{number(comparison.current_kwh, 0)} kWh consommés, soit "
            f"{number(comparison.change_pct, 0, sign=True)} % par rapport "
            "aux 24 h précédentes."
        )
    else:
        energy_text = (
            f"{number(comparison.current_kwh, 0)} kWh consommés "
            "(pas assez d'historique pour comparer)."
        )
    accuracy = recent_accuracy(measurements, frame, hours=24)
    accuracy_text = (
        f"Écart moyen de {number(accuracy.mae_kwh)} kWh par quart d'heure entre "
        f"prévu et réel ({accuracy.points} points comparés)."
        if accuracy is not None
        else "Donnée insuffisante : aucune prévision à comparer au réel."
    )
    usual = usual_peak_hour(measurements)
    peak_text = (
        f"Vers {usual.hour} h–{usual.hour + 1} h : {number(usual.mean_kwh)} {UNIT} "
        f"en moyenne sur {usual.days} jours de semaine."
        if usual is not None
        else "Donnée insuffisante : aucun jour de semaine complet."
    )
    components.facts(
        [
            Fact("⚡", "Énergie des dernières 24 h", energy_text),
            Fact("🎯", "Fiabilité des prévisions (24 h)", accuracy_text),
            Fact("🕘", "Heure de pointe habituelle", peak_text),
        ]
    )

with right.container(border=True, height="stretch"):
    st.markdown("### Énergie par jour (7 derniers jours)")
    days = daily_energy(measurements, days=7)
    st.plotly_chart(
        charts.daily_energy(days), width="stretch", config=charts.PLOTLY_CONFIG
    )
    if not days["complete"].all():
        st.markdown(
            '<span class="sw-note">Barres claires : journée incomplète dans '
            "les données.</span>",
            unsafe_allow_html=True,
        )
