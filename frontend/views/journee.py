"""Page « Journée » : prévisions en lot et comparaison avec le réel."""

from __future__ import annotations

import altair as alt
import streamlit as st

from api_client import ApiClient, ApiError
from mesures import compare_with_actuals, error_metrics, format_kwh, to_observations
from ui import choose_measurements

COLORS = {"Réel": "#52514e", "Prévu": "#2a78d6"}

st.title("Prévisions sur une période")
st.write(
    "L'API prévoit chaque quart d'heure qui dispose d'assez de passé (route "
    "`/predict/batch`). Avec 2 jours de mesures, on obtient la seconde journée "
    "complète. Quand la valeur réelle de l'instant prévu est dans le fichier, "
    "on mesure l'erreur."
)

measurements = choose_measurements("journee")
if measurements is not None and st.button("Prévoir la période", type="primary"):
    try:
        with st.spinner("Appel de l'API..."):
            result = ApiClient().predict_batch(to_observations(measurements))
    except ApiError as exc:
        st.error(exc.message)
        st.stop()

    comparison = compare_with_actuals(result["predictions"], measurements)
    metrics = error_metrics(comparison)
    cols = st.columns(3)
    cols[0].metric("Prévisions", result["n_predictions"])
    if metrics is None:
        st.info(
            "Aucune valeur réelle disponible pour les instants prévus : "
            "l'erreur ne peut pas être calculée."
        )
    else:
        cols[1].metric("MAE (erreur moyenne)", format_kwh(metrics["mae"]))
        cols[2].metric("RMSE", format_kwh(metrics["rmse"]))
        st.caption(
            f"Erreurs calculées sur {metrics['n']} instants dont le réel est connu. "
            "Les prévisions au-delà de la dernière mesure n'ont pas encore de réel."
        )

    long = comparison.rename(columns={"reel": "Réel", "prevu": "Prévu"}).melt(
        id_vars="instant", var_name="Série", value_name="kWh"
    )
    chart = (
        alt.Chart(long.dropna())
        .mark_line()
        .encode(
            x=alt.X("instant:T", title=None),
            y=alt.Y("kWh:Q", title="kWh / 15 min"),
            color=alt.Color(
                "Série:N",
                scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("instant:T", format="%d/%m %H:%M"),
                "Série:N",
                "kWh:Q",
            ],
        )
    )
    st.altair_chart(chart, width="stretch")
    st.caption(f"Modèle {result['model_name']} (version {result['model_version']}).")
    with st.expander("Voir le tableau des prévisions"):
        st.dataframe(comparison, width="stretch", hide_index=True)
    st.download_button(
        "Télécharger les prévisions (CSV)",
        comparison.to_csv(index=False).encode("utf-8"),
        file_name="previsions_steelwatt.csv",
        mime="text/csv",
    )
