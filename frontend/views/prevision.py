"""Page « Prévision » : la prochaine heure face au seuil d'alerte.

La prévision vient uniquement du service de prévision ; le seuil est réglé
par l'utilisateur (proposition : 90e centile des mesures réelles).
"""

from __future__ import annotations

import math

import streamlit as st

import charts
import components
import services
import style
from analyses import (
    ATTENTION_RATIO,
    alert_level,
    default_threshold,
    exceedances,
    last_hours,
    latest_reading,
)
from components import NO_DATA, Card, Fact, Row
from ui import number, require_measurements

UNIT = "kWh / 15 min"
HISTORY_HOURS = 24 * 7  # dépassements comptés sur 7 jours
CHART_HOURS = 12
THRESHOLD_KEY = "alert_threshold"

measurements = require_measurements()
state = services.service_state()
components.banner("Prévision", measurements, state.online, state.horizon)

proposed = default_threshold(measurements)
threshold = float(st.session_state.get(THRESHOLD_KEY, proposed))
attention = ATTENTION_RATIO * threshold
now = latest_reading(measurements)

# Prévisions des 7 derniers jours et de l'heure à venir, en un minimum d'envois.
forecast = None
if state.online and state.required:
    horizon_steps = int(state.info.data["horizon_minutes"]) // 15
    sent = HISTORY_HOURS * 4 + horizon_steps + state.required - 1
    with st.spinner("Calcul des prévisions…"):
        forecast = services.forecasts(measurements.tail(sent), state.required)
frame = (
    forecast.frame if forecast is not None and forecast.ok else services.EMPTY_FORECASTS
)
upcoming = frame[frame["target_timestamp"] > now.timestamp]
latest = frame.iloc[-1] if not frame.empty else None

title = f"Prévision à {state.horizon}" if state.horizon else "Prévision"
if latest is not None:
    value = float(latest["prediction_kwh"])
    level = alert_level(value, threshold)
    margin = threshold - value
    top = upcoming.loc[upcoming["prediction_kwh"].idxmax()]
    cards = [
        Card(
            title,
            number(value),
            UNIT,
            f"Pour {latest['target_timestamp']:%H:%M} le "
            f"{latest['target_timestamp']:%d/%m}",
            accent=style.FORECAST,
        ),
        Card(
            "Statut",
            level,
            foot=f"Attention dès {number(attention, 0)} kWh",
            accent=components.level_color(level),
        ),
        Card(
            "Marge avant le seuil" if margin >= 0 else "Dépassement prévu",
            number(abs(margin)),
            "kWh",
            f"Prévision à {number(100 * value / threshold, 0)} % du seuil",
            accent=components.level_color(level),
        ),
        Card(
            "Maximum dans l'heure",
            number(float(top["prediction_kwh"])),
            UNIT,
            f"Prévu à {top['target_timestamp']:%H:%M}",
            accent=style.FORECAST,
        ),
    ]
else:
    cards = [
        Card(title, NO_DATA, foot="Prévision indisponible", accent=style.ALERT),
        Card("Statut", NO_DATA, foot="Nécessite la prévision", accent=style.ALERT),
        Card("Marge avant le seuil", NO_DATA, foot="Nécessite la prévision"),
        Card("Maximum dans l'heure", NO_DATA, foot="Nécessite la prévision"),
    ]
components.cards(cards)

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
with st.container(border=True):
    st.markdown("### Prévision face au seuil d'alerte")
    left, right = st.columns([1, 2], gap="large")
    with left:
        if latest is not None:
            st.plotly_chart(
                charts.gauge(
                    value, threshold, attention, components.level_color(level)
                ),
                width="stretch",
                config={"displayModeBar": False},
            )
            st.markdown(
                '<div style="text-align:center">'
                f'<p class="sw-note">{UNIT} prévus à '
                f"{latest['target_timestamp']:%H:%M}</p>"
                f"{components.level_pill(level)}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<p class="sw-note">Jauge indisponible sans prévision.</p>',
                unsafe_allow_html=True,
            )
        ceiling = float(5 * math.ceil(measurements["usage_kwh"].max() * 1.2 / 5))
        st.slider(
            "Seuil d'alerte (kWh / 15 min)",
            min_value=5.0,
            max_value=max(ceiling, proposed),
            value=proposed,
            step=1.0,
            format="%.0f",
            key=THRESHOLD_KEY,
            help="Valeur proposée : 90e centile des mesures réelles "
            "(seuls 10 % des quarts d'heure le dépassent).",
        )
    with right:
        window = last_hours(measurements, CHART_HOURS)
        st.plotly_chart(
            charts.day_with_forecast(
                window,
                frame[frame["target_timestamp"] > window["timestamp"].iloc[0]],
                state.horizon,
                threshold=threshold,
                attention=attention,
            ),
            width="stretch",
            config=charts.PLOTLY_CONFIG,
        )

left, right = st.columns(2)
with left.container(border=True, height="stretch"):
    st.markdown("### Heure à venir")
    if upcoming.empty:
        st.markdown(
            '<p class="sw-note">Prévision indisponible.</p>', unsafe_allow_html=True
        )
    else:
        components.rows(
            [
                Row(
                    f"à {r.target_timestamp:%H:%M}",
                    f"{number(r.prediction_kwh)} {UNIT}",
                    alert_level(r.prediction_kwh, threshold),
                )
                for r in upcoming.itertuples()
            ]
        )

with right.container(border=True, height="stretch"):
    st.markdown("### Dépassements sur 7 jours")
    counts = exceedances(measurements, frame, threshold, hours=HISTORY_HOURS)
    real_text = (
        f"{counts.actual} quarts d'heure au-dessus de {number(threshold, 0)} kWh "
        f"(soit {number(counts.actual / 4, 1)} h)."
    )
    if not counts.compared:
        anticipated_text = false_text = "Donnée insuffisante : prévision indisponible."
    else:
        anticipated_text = (
            f"{counts.anticipated} sur {counts.actual} étaient annoncés par la "
            "prévision."
            if counts.actual
            else "Aucun dépassement réel à anticiper."
        )
        false_text = (
            f"{counts.false_alarms} alerte(s) prévue(s) sans dépassement réel, "
            f"sur {counts.compared} quarts d'heure comparés."
        )
    components.facts(
        [
            Fact("📈", "Dépassements réels", real_text),
            Fact("🎯", "Dépassements anticipés", anticipated_text),
            Fact("🔕", "Fausses alertes", false_text),
        ]
    )
