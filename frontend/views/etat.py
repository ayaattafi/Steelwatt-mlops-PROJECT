"""Page « État » : santé de l'API et description du modèle servi."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from api_client import ApiClient, ApiError

METRIC_LABELS = {
    "rmse": "RMSE (kWh)",
    "mae": "MAE (kWh)",
    "r2": "R²",
    "mape": "MAPE (%)",
    "gain_vs_persistence": "Gain vs persistance",
}

st.title("État du service")
st.button("Actualiser")

client = ApiClient()
try:
    health = client.health()
except ApiError as exc:
    st.error(exc.message)
    st.stop()

if health.get("model_loaded"):
    st.success("API en ligne, modèle chargé.")
else:
    st.warning(
        "API en ligne, mais aucun modèle n'est chargé : "
        "les prévisions sont indisponibles."
    )
    st.stop()

try:
    info = client.model_info()
except ApiError as exc:
    st.error(exc.message)
    st.stop()

cols = st.columns(4)
cols[0].metric("Modèle", info["model_name"])
cols[1].metric("Version (registry)", info["model_version"] or "—")
cols[2].metric("Horizon", f"{info['horizon_minutes']} min")
cols[3].metric("Mesures requises", info["required_observations"])
st.caption(
    f"Type : {'série temporelle' if info['model_type'] == 'series' else 'tabulaire'}"
    f" — champion choisi sur : {info.get('selection_metric') or '—'}."
)

st.subheader("Scores sur la validation (septembre – octobre 2018)")
scores = pd.DataFrame(
    [
        {"Métrique": METRIC_LABELS.get(k, k), "Valeur": round(v, 3)}
        for k, v in info["validation_metrics"].items()
    ]
)
st.dataframe(scores, hide_index=True)

with st.expander(f"Features utilisées ({len(info['features'])})"):
    st.write(", ".join(info["features"]))
