"""Page « Prévision » : consommation prévue 1 h après la dernière mesure."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from api_client import ApiClient, ApiError
from mesures import format_kwh, to_observations
from ui import choose_measurements

ACTUAL_COLOR, FORECAST_COLOR = "#52514e", "#2a78d6"
HISTORY_SHOWN: int = 96  # dernières 24 h affichées

st.title("Prévision à 1 heure")
st.write(
    "L'API reçoit les dernières mesures de l'usine et prévoit la consommation "
    "du quart d'heure situé **1 heure après la dernière mesure**."
)

measurements = choose_measurements("prevision")
if measurements is not None and st.button("Prévoir", type="primary"):
    try:
        with st.spinner("Appel de l'API..."):
            result = ApiClient().predict(to_observations(measurements))
    except ApiError as exc:
        st.error(exc.message)
        st.stop()

    target = pd.Timestamp(result["target_timestamp"])
    st.metric(
        f"Consommation prévue le {target:%d/%m/%Y à %H:%M}",
        format_kwh(result["prediction_kwh"]),
    )
    st.caption(
        f"Modèle {result['model_name']} (version {result['model_version']}), "
        f"à partir de la mesure de {pd.Timestamp(result['timestamp']):%H:%M}."
    )

    history = measurements.tail(HISTORY_SHOWN)
    actual = (
        alt.Chart(history)
        .mark_line(color=ACTUAL_COLOR)
        .encode(
            x=alt.X("timestamp:T", title=None),
            y=alt.Y("usage_kwh:Q", title="kWh / 15 min"),
            tooltip=[alt.Tooltip("timestamp:T", format="%d/%m %H:%M"), "usage_kwh:Q"],
        )
    )
    point = (
        alt.Chart(
            pd.DataFrame(
                {"timestamp": [target], "usage_kwh": [result["prediction_kwh"]]}
            )
        )
        .mark_point(color=FORECAST_COLOR, size=120, filled=True)
        .encode(x="timestamp:T", y="usage_kwh:Q")
    )
    st.altair_chart(actual + point, width="stretch")
    st.caption("Gris : mesures des dernières 24 h. Point bleu : prévision à 1 h.")
