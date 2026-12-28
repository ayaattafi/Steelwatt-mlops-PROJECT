"""Page « Modèle » : qui prévoit, avec quelle fiabilité, et l'état technique.

Seule page où les termes techniques (API, routes, erreurs complètes) sont affichés.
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
gain = scores.get("gain_vs_persistence")

forecast = services.NO_FORECASTS
if state.online:
    with st.spinner("Calcul des prévisions sur les données affichées…"):
        forecast = services.forecasts(measurements, state.required)
pairs = actual_vs_predicted(measurements, forecast.frame)
live = error_metrics(pairs) if not pairs.empty else None

if info:
    metric = (info["selection_metric"] or "").removeprefix("val_").upper()
    model_card = Card(
        "Modèle en service",
        info["model_name"],
        f"v{info['model_version']}" if info["model_version"] else "",
        f"Choisi sur la {metric} de validation (sept.–oct.)",
        accent=style.FORECAST,
    )
else:
    model_card = Card(
        "Modèle en service",
        NO_DATA,
        foot="Description indisponible",
        accent=style.ALERT,
    )

if live:
    live_card = Card(
        "Erreur sur vos données",
        number(live["mae"]),
        UNIT,
        f"MAE sur {live['n']} quarts d'heure affichés",
        accent=style.FORECAST,
    )
else:
    live_card = Card("Erreur sur vos données", NO_DATA, foot="Nécessite les prévisions")

components.cards(
    [
        model_card,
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
        live_card,
    ]
)

if not state.info.ok:
    st.error(f"Détail technique : {state.info.error}", icon=":material/error:")
elif not forecast.ok:
    st.error(f"Détail technique : {forecast.error.error}", icon=":material/error:")

st.write("")
with st.container(border=True):
    st.markdown("### Réel contre prévu sur les données affichées")
    if pairs.empty:
        components.note("Prévisions indisponibles : impossible de comparer.")
    else:
        st.plotly_chart(
            charts.scatter_actual_predicted(pairs),
            width="stretch",
            config=charts.PLOTLY_CONFIG,
        )
        components.note(
            "Chaque point est un quart d'heure : plus il est proche de la "
            "diagonale, meilleure est la prévision."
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
        components.note("Liste indisponible.")

with right.container(border=True, height="stretch"):
    st.markdown("### Scores et état technique")
    score_rows = []
    for key, (label, meaning) in SCORE_HELP.items():
        if key in scores:
            value = scores[key]
            if key == "r2":
                text = number(value, 3)
            elif key == "mape":
                text = f"{number(value, 1)} %"
            else:
                text = number(value)
            score_rows.append([label, text, meaning])
    if score_rows:
        components.table(
            ["Score (validation)", "Valeur", "Explication"], score_rows, wrap_last=True
        )
    if health.ok:
        loaded = "oui" if health.data.get("model_loaded") else "non"
        health_text = f"{health.data.get('status')} · modèle chargé : {loaded}"
    else:
        health_text = f"échec ({health.status_code or 'injoignable'})"
    technical = [["Adresse de l'API", api_url()], ["GET /health", health_text]]
    if info:
        technical += [
            ["Type de modèle", info["model_type"]],
            ["Horizon", f"{info['horizon_minutes']} min"],
            ["Mesures nécessaires", f"{info['required_observations']} (passé requis)"],
            ["Prévisions", "POST /predict/batch, lots de 2 000 mesures maximum"],
        ]
    st.write("")
    components.table(["Élément", "Valeur"], technical, wrap_last=True)
