"""Page « Accueil » : la situation de l'usine en un coup d'œil."""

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
WINDOW_HOURS = 24

measurements = require_measurements()
state = services.service_state()
components.banner("Accueil", measurements, state.online, state.horizon)

now = latest_reading(measurements)
top = peak(measurements, hours=WINDOW_HOURS)
forecast = services.recent_forecasts(measurements, state, WINDOW_HOURS)
frame = forecast.frame
title = f"Prévision à {state.horizon}" if state.horizon else "Prévision"

if frame.empty:
    forecast_card = Card(
        title, NO_DATA, foot="Prévision indisponible", accent=style.ALERT
    )
    change_card = Card(
        "Variation prévue", NO_DATA, foot="Nécessite la prévision", accent=style.ALERT
    )
else:
    latest = frame.iloc[-1]
    value = float(latest["prediction_kwh"])
    target = latest["target_timestamp"]
    change = variation(now.value, value)
    forecast_card = Card(
        title,
        number(value),
        UNIT,
        f"Pour {target:%H:%M} le {target:%d/%m}",
        accent=style.FORECAST,
    )
    if change.delta_pct is None:
        change_card = Card(
            "Variation prévue",
            number(change.delta_kwh, sign=True),
            "kWh",
            "% non calculé : consommation actuelle quasi nulle",
            accent=style.FORECAST,
        )
    else:
        trend = "hausse" if change.delta_kwh > 0 else "baisse"
        change_card = Card(
            "Variation prévue",
            f"{number(change.delta_pct, 0, sign=True)} %",
            "",
            f"{number(change.delta_kwh, sign=True)} kWh · {trend}",
            accent=style.FORECAST,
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
components.service_warning(state, forecast)

st.write("")
window = last_hours(measurements, WINDOW_HOURS)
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
    comparison = energy_vs_previous(measurements, hours=WINDOW_HOURS)
    if comparison.change_pct is None:
        energy_text = (
            f"{number(comparison.current_kwh, 0)} kWh consommés "
            "(pas assez d'historique pour comparer)."
        )
    else:
        energy_text = (
            f"{number(comparison.current_kwh, 0)} kWh consommés, soit "
            f"{number(comparison.change_pct, 0, sign=True)} % par rapport "
            "aux 24 h précédentes."
        )
    accuracy = recent_accuracy(measurements, frame, hours=WINDOW_HOURS)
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
        components.note("Barres claires : journée incomplète dans les données.")
