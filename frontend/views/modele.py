"""Page « Modèle » : qui prévoit, avec quelle fiabilité, et l'état technique.

Seule page où les termes techniques (API, routes, messages d'erreur complets)
sont affichés. Les scores de validation viennent de ``/model-info`` ; la
fiabilité sur les données affichées est recalculée à partir des prévisions
renvoyées par l'API.
"""

from __future__ import annotations

import streamlit as st

import charts
import components
import services
import style
from analyses import actual_vs_predicted, describe_feature
from api_client import api_url
from components import NO_DATA, Card
from mesures import error_metrics
from ui import number, require_measurements

UNIT = "kWh / 15 min"
SCORE_HELP: dict[str, tuple[str, str]] = {
    "mae": ("MAE", "Écart moyen entre prévu et réel, en kWh / 15 min."),
    "rmse": ("RMSE", "Comme la MAE, mais pèse davantage les gros écarts."),
    "r2": ("R²", "Part des variations de consommation expliquée (1 = parfait)."),
    "mape": ("MAPE", "Écart moyen en % (au-dessus de 5 kWh seulement)."),
}

measurements = require_measurements()
state = services.service_state()
health = services.call("health")
components.banner("Modèle", measurements, state.online, state.horizon)

info = state.info.data if state.info.ok else None
scores = info["validation_metrics"] if info else {}

forecast = None
if state.online and state.required:
    with st.spinner("Calcul des prévisions sur les données affichées…"):
        forecast = services.forecasts(measurements, state.required)
pairs = (
    actual_vs_predicted(measurements, forecast.frame)
    if forecast is not None and forecast.ok
    else None
)
live = (
    error_metrics(pairs.rename(columns={"timestamp": "instant"}))
    if pairs is not None and not pairs.empty
    else None
)

gain = scores.get("gain_vs_persistence")
components.cards(
    [
        Card(
            "Modèle en service",
            info["model_name"] if info else NO_DATA,
            f"v{info['model_version']}" if info and info["model_version"] else "",
            (
                "Choisi sur la "
                f"{(info['selection_metric'] or '').removeprefix('val_').upper()} "
                "de validation (sept.–oct.)"
                if info
                else "Description indisponible"
            ),
            accent=style.FORECAST if info else style.ALERT,
        ),
        Card(
            "Erreur moyenne (validation)",
            number(scores["mae"]) if "mae" in scores else NO_DATA,
            UNIT if "mae" in scores else "",
            "MAE sur sept.–oct., données jamais vues à l'entraînement",
            accent=style.FORECAST,
        ),
        Card(
            "Gain sur la persistance",
            number(100 * gain, 0) if gain is not None else NO_DATA,
            "%" if gain is not None else "",
            "Erreur réduite par rapport à « dans 1 h = maintenant »",
            accent=style.FORECAST,
        ),
        Card(
            "Erreur sur vos données",
            number(live["mae"]) if live else NO_DATA,
            UNIT if live else "",
            (
                f"MAE sur {live['n']} quarts d'heure affichés"
                if live
                else "Nécessite les prévisions"
            ),
            accent=style.FORECAST if live else style.MUTED,
        ),
    ]
)

if not state.info.ok:
    st.error(f"Détail technique : {state.info.error}", icon=":material/error:")
elif forecast is not None and not forecast.ok:
    st.error(f"Détail technique : {forecast.error.error}", icon=":material/error:")

st.write("")
with st.container(border=True):
    st.markdown("### Réel contre prévu sur les données affichées")
    if pairs is None or pairs.empty:
        st.markdown(
            '<p class="sw-note">Prévisions indisponibles : impossible de comparer.</p>',
            unsafe_allow_html=True,
        )
    else:
        st.plotly_chart(
            charts.scatter_actual_predicted(pairs),
            width="stretch",
            config=charts.PLOTLY_CONFIG,
        )
        st.markdown(
            '<span class="sw-note">Chaque point est un quart d\'heure : plus il est '
            "proche de la diagonale, meilleure est la prévision.</span>",
            unsafe_allow_html=True,
        )

left, right = st.columns(2)
with left.container(border=True, height="stretch"):
    st.markdown("### Ce que regarde le modèle")
    if info:
        components.table(
            ["Signification", "Nom technique"],
            [[describe_feature(name), name] for name in info["features"]],
            wrap_last=True,
        )
    else:
        st.markdown(
            '<p class="sw-note">Liste indisponible.</p>', unsafe_allow_html=True
        )

with right.container(border=True, height="stretch"):
    st.markdown("### Scores et état technique")
    score_rows = []
    for key, (label, meaning) in SCORE_HELP.items():
        if key in scores:
            value = scores[key]
            text = (
                number(value, 3)
                if key == "r2"
                else f"{number(value, 1)} %" if key == "mape" else number(value)
            )
            score_rows.append([label, text, meaning])
    if score_rows:
        components.table(
            ["Score (validation)", "Valeur", "Explication"], score_rows, wrap_last=True
        )
    technical = [
        ["Adresse de l'API", api_url()],
        [
            "GET /health",
            (
                f"{health.data.get('status')} · modèle chargé : "
                f"{'oui' if health.data.get('model_loaded') else 'non'}"
                if health.ok
                else f"échec ({health.status_code or 'injoignable'})"
            ),
        ],
    ]
    if info:
        technical += [
            ["Type de modèle", info["model_type"]],
            ["Horizon", f"{info['horizon_minutes']} min"],
            ["Mesures nécessaires", f"{info['required_observations']} (passé requis)"],
            ["Prévisions", "POST /predict/batch, lots de 2 000 mesures maximum"],
        ]
    st.write("")
    components.table(["Élément", "Valeur"], technical, wrap_last=True)
