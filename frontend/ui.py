"""Éléments d'interface partagés par les pages."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from mesures import EXAMPLE_CSV, CsvFormatError, read_measurements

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
