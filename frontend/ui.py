"""Éléments d'interface partagés par les pages."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd
import streamlit as st

from mesures import (
    DASHBOARD_EXAMPLE_CSV,
    EXAMPLE_CSV,
    CsvFormatError,
    read_measurements,
)

SOURCE_EXAMPLE: str = "Exemple fourni (2 jours de décembre 2018)"
SOURCE_UPLOAD: str = "Importer un fichier CSV"


def choose_measurements(key: str) -> pd.DataFrame | None:
    """Laisse choisir l'exemple ou un CSV importé, et affiche un résumé.

    Args:
        key: Préfixe unique des widgets de la page.

    Returns:
        Les mesures lues, ou ``None`` si rien n'est encore chargé ou si le
        fichier est invalide (le message d'erreur est alors affiché).
    """
    source = st.radio(
        "Mesures à envoyer à l'API",
        (SOURCE_EXAMPLE, SOURCE_UPLOAD),
        key=f"{key}_source",
        horizontal=True,
    )
    if source == SOURCE_UPLOAD:
        uploaded = st.file_uploader(
            "Fichier CSV (une ligne par quart d'heure)",
            type="csv",
            key=f"{key}_file",
            help="Colonnes : timestamp, usage_kwh, lagging_reactive_power_kvarh, "
            "leading_reactive_power_kvarh, lagging_power_factor, "
            "leading_power_factor.",
        )
        if uploaded is None:
            st.info("Importez un fichier CSV pour continuer.")
            return None
        data_source = uploaded
    else:
        data_source = EXAMPLE_CSV
    try:
        measurements = read_measurements(data_source)
    except CsvFormatError as exc:
        st.error(f"Fichier refusé : {exc}")
        return None
    first, last = measurements["timestamp"].iloc[[0, -1]]
    st.caption(
        f"{len(measurements)} mesures, du {first:%d/%m/%Y %H:%M} "
        f"au {last:%d/%m/%Y %H:%M}."
    )
    return measurements


# --- Tableau de bord (v2) ------------------------------------------------------

DASHBOARD_EXAMPLE: str = "Exemple : décembre 2018 (4 semaines)"
MEASUREMENTS_KEY: str = "measurements"
MEASUREMENTS_ERROR_KEY: str = "measurements_error"


@st.cache_data(show_spinner=False)
def _read_cached(source: bytes | str) -> pd.DataFrame:
    """Lit un CSV (chemin ou contenu importé) une seule fois par contenu."""
    data = io.BytesIO(source) if isinstance(source, bytes) else source
    return read_measurements(data)


def sidebar_data_source() -> None:
    """Choix des mesures dans le menu latéral, partagé par toutes les pages."""
    st.markdown("**Données**")
    source = st.radio(
        "Mesures analysées",
        (DASHBOARD_EXAMPLE, SOURCE_UPLOAD),
        key="dashboard_source",
        label_visibility="collapsed",
    )
    st.session_state[MEASUREMENTS_KEY] = None
    st.session_state[MEASUREMENTS_ERROR_KEY] = None
    if source == SOURCE_UPLOAD:
        uploaded = st.file_uploader(
            "Fichier CSV (une ligne par quart d'heure)",
            type="csv",
            key="dashboard_file",
            help="Colonnes : timestamp, usage_kwh, lagging_reactive_power_kvarh, "
            "leading_reactive_power_kvarh, lagging_power_factor, "
            "leading_power_factor ; facultatif : load_type.",
        )
        if uploaded is None:
            return
        content: bytes | str = uploaded.getvalue()
    else:
        content = str(DASHBOARD_EXAMPLE_CSV)
    try:
        st.session_state[MEASUREMENTS_KEY] = _read_cached(content)
    except CsvFormatError as exc:
        st.session_state[MEASUREMENTS_ERROR_KEY] = f"Fichier refusé : {exc}"


def require_measurements() -> pd.DataFrame:
    """Renvoie les mesures choisies, ou arrête la page avec un message clair."""
    error = st.session_state.get(MEASUREMENTS_ERROR_KEY)
    if error:
        st.error(error)
        st.stop()
    measurements = st.session_state.get(MEASUREMENTS_KEY)
    if measurements is None:
        st.info("Importez un fichier CSV dans le menu de gauche pour commencer.")
        st.stop()
    return measurements


def fmt(value: float, unit: str, decimals: int = 2) -> str:
    """Nombre à la française avec son unité (« 1 234,50 kWh / 15 min »)."""
    text = f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",")
    return f"{text} {unit}"


def kpi(
    column: Any,
    label: str,
    value: str,
    source: str,
    delta: str | None = None,
    delta_color: str = "normal",
) -> None:
    """Carte de chiffre clé : valeur, variation éventuelle et origine du chiffre.

    Args:
        column: Colonne Streamlit où placer la carte.
        label: Intitulé.
        value: Valeur formatée avec son unité.
        source: Origine du chiffre (ex. « réel », « prévision de l'API »).
        delta: Variation affichée sous la valeur.
        delta_color: ``normal``, ``inverse`` ou ``off``.
    """
    with column.container(border=True):
        st.metric(label, value, delta=delta, delta_color=delta_color)
        st.caption(source)


def api_badge(health: Any) -> None:
    """Badge d'état de l'API dans le menu latéral."""
    if not health.ok:
        st.badge("API injoignable", icon=":material/error:", color="red")
    elif health.data.get("model_loaded"):
        st.badge("API en ligne", icon=":material/check_circle:", color="green")
    else:
        st.badge("API sans modèle", icon=":material/warning:", color="orange")
