"""Page « Journée » : prévu contre réel sur un jour choisi.

Les prévisions viennent du service de prévision ; les écarts (MAE, RMSE) sont
calculés ici, seulement sur les quarts d'heure qui ont une prévision.
"""

from __future__ import annotations

import streamlit as st

import charts
import components
import services
import style
from analyses import (
    STEP,
    complete_days,
    day_comparison,
    day_label,
    day_positions,
    errors_by_hour,
    largest_gaps,
    to_export,
)
from components import NO_DATA, Card
from mesures import error_metrics
from ui import number, require_measurements

UNIT = "kWh / 15 min"

measurements = require_measurements()
state = services.service_state()
components.banner("Journée", measurements, state.online, state.horizon)

days = complete_days(measurements)
if not days:
    st.info("Aucune journée complète (96 quarts d'heure) dans ces données.")
    st.stop()

choice, _, export = st.columns([1, 2, 1], vertical_alignment="bottom")
day = choice.selectbox(
    "Jour analysé",
    days,
    index=len(days) - 1,
    format_func=day_label,
    key="journee_day",
)

forecast = None
if state.online and state.required:
    first, last = day_positions(measurements, day)
    with st.spinner("Calcul des prévisions du jour…"):
        forecast = services.forecasts_for_targets(
            measurements,
            first,
            last,
            state.required,
            int(state.info.data["horizon_minutes"]) // 15,
        )
frame = (
    forecast.frame if forecast is not None and forecast.ok else services.EMPTY_FORECASTS
)
comparison = day_comparison(measurements, frame, day)
known = comparison.dropna(subset=["prevu"])
metrics = error_metrics(
    known.rename(columns={"timestamp": "instant"})[["instant", "prevu", "reel"]]
)

export.download_button(
    "Exporter en CSV",
    data=to_export(comparison),
    file_name=f"steelwatt_journee_{day:%Y-%m-%d}.csv",
    mime="text/csv",
    icon=":material/download:",
    width="stretch",
)

real_kwh = float(comparison["reel"].sum())
cards = [
    Card(
        "Énergie réelle",
        number(real_kwh, 0),
        "kWh",
        f"Mesures réelles du {day:%d/%m}",
        accent=style.ACTUAL,
    )
]
if metrics is not None:
    predicted_kwh = float(known["prevu"].sum())
    compared_real = float(known["reel"].sum())
    if compared_real > 0:
        share = 100 * (predicted_kwh - compared_real) / compared_real
        gap_pct = f"{number(share, 1, sign=True)} % par rapport au réel"
    else:
        gap_pct = "Réel nul : écart en % non calculé"
    coverage = "" if metrics["n"] == len(comparison) else f" · {metrics['n']}/96 prévus"
    cards += [
        Card(
            "Énergie prévue",
            number(predicted_kwh, 0),
            "kWh",
            gap_pct + coverage,
            accent=style.FORECAST,
        ),
        Card(
            "Erreur moyenne (MAE)",
            number(metrics["mae"]),
            UNIT,
            "Écart moyen entre prévu et réel",
            accent=style.FORECAST,
        ),
        Card(
            "Erreur quadratique (RMSE)",
            number(metrics["rmse"]),
            UNIT,
            "Pèse davantage les gros écarts",
            accent=style.FORECAST,
        ),
    ]
else:
    cards += [
        Card(
            "Énergie prévue", NO_DATA, foot="Prévision indisponible", accent=style.ALERT
        ),
        Card("Erreur moyenne (MAE)", NO_DATA, foot="Nécessite la prévision"),
        Card("Erreur quadratique (RMSE)", NO_DATA, foot="Nécessite la prévision"),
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
elif metrics is None:
    st.info("Pas assez de mesures avant ce jour pour le prévoir.")

st.write("")
with st.container(border=True):
    st.markdown(f"### Réel et prévu · {day_label(day)}")
    st.plotly_chart(
        charts.actual_vs_forecast(comparison, state.horizon),
        width="stretch",
        config=charts.PLOTLY_CONFIG,
    )

left, right = st.columns(2)
with left.container(border=True, height="stretch"):
    st.markdown("### Erreur moyenne par heure")
    if known.empty:
        st.markdown(
            '<p class="sw-note">Prévision indisponible.</p>', unsafe_allow_html=True
        )
    else:
        st.plotly_chart(
            charts.hourly_errors(errors_by_hour(comparison)),
            width="stretch",
            config=charts.PLOTLY_CONFIG,
        )

with right.container(border=True, height="stretch"):
    st.markdown("### Les 5 plus gros écarts")
    if known.empty:
        st.markdown(
            '<p class="sw-note">Prévision indisponible.</p>', unsafe_allow_html=True
        )
    else:
        components.table(
            ["Quart d'heure", "Réel", "Prévu", "Écart"],
            [
                [
                    f"{(r.timestamp - STEP):%H:%M}–{r.timestamp:%H:%M}",
                    f"{number(r.reel)} kWh",
                    f"{number(r.prevu)} kWh",
                    f"{number(r.ecart, sign=True)} kWh",
                ]
                for r in largest_gaps(comparison).itertuples()
            ],
            colors=["", style.ACTUAL, style.FORECAST, ""],
        )
        st.markdown(
            '<p class="sw-note">Écart positif : la prévision était trop haute.</p>',
            unsafe_allow_html=True,
        )
