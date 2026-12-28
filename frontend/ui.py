"""Éléments d'interface partagés par les pages."""

from __future__ import annotations

import io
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

DASHBOARD_EXAMPLE: str = "Exemple (4 semaines)"
MEASUREMENTS_KEY: str = "measurements"
MEASUREMENTS_ERROR_KEY: str = "measurements_error"


@st.cache_data(show_spinner=False)
def _read_cached(source: bytes | str) -> pd.DataFrame:
    """Lit un CSV (chemin ou contenu importé) une seule fois par contenu."""
    data = io.BytesIO(source) if isinstance(source, bytes) else source
    return read_measurements(data)


def sidebar_data_source() -> None:
    """Choix des mesures dans le menu latéral, partagé par toutes les pages."""
    source = st.radio(
        "Données analysées",
        (DASHBOARD_EXAMPLE, SOURCE_UPLOAD),
        key="dashboard_source",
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


def number(value: float, decimals: int = 2, sign: bool = False) -> str:
    """Nombre à la française (« 1 234,50 »), signe « + » facultatif."""
    text = f"{value:{'+' if sign else ''},.{decimals}f}"
    return text.replace(",", "\u202f").replace(".", ",").replace("-", "−")


def fmt(value: float, unit: str, decimals: int = 2) -> str:
    """Nombre à la française avec son unité (« 1 234,50 kWh / 15 min »)."""
    return f"{number(value, decimals)} {unit}"
