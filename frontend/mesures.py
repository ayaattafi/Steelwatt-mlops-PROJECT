"""Lecture du CSV de mesures et comparaison des prévisions avec le réel.

Ce module ne calcule **aucune feature** : il vérifie le fichier, le convertit
au format JSON attendu par l'API, puis compare les prévisions renvoyées par
l'API aux valeurs réelles présentes dans le fichier.
"""

from __future__ import annotations

from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd

EXAMPLE_CSV: Path = Path(__file__).parent / "exemple_mesures.csv"
# Exemple du tableau de bord : 4 semaines réelles (22/11 → 20/12/2018),
# période de test jamais vue par le modèle.
DASHBOARD_EXAMPLE_CSV: Path = Path(__file__).parent / "exemple_tableau_de_bord.csv"
TIMESTAMP: str = "timestamp"
USAGE: str = "usage_kwh"
# Colonne facultative (analyse seulement) : jamais envoyée à l'API.
LOAD_TYPE: str = "load_type"
# Colonnes attendues : exactement les champs d'une observation de l'API.
API_COLUMNS: tuple[str, ...] = (
    TIMESTAMP,
    USAGE,
    "lagging_reactive_power_kvarh",
    "leading_reactive_power_kvarh",
    "lagging_power_factor",
    "leading_power_factor",
)


class CsvFormatError(ValueError):
    """Le fichier importé n'a pas le format attendu."""


def read_measurements(source: str | Path | IO[Any]) -> pd.DataFrame:
    """Lit et vérifie un CSV de mesures au pas de 15 min.

    Args:
        source: Chemin ou fichier importé.

    Returns:
        Les mesures, colonnes dans l'ordre de l'API (plus ``load_type`` si
        elle est présente), horodatages convertis.

    Raises:
        CsvFormatError: Si le fichier est vide, illisible ou incomplet.
    """
    try:
        frame = pd.read_csv(source)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise CsvFormatError("Le fichier n'est pas un CSV lisible.") from exc
    missing = [col for col in API_COLUMNS if col not in frame.columns]
    if missing:
        raise CsvFormatError(
            f"Colonnes manquantes : {', '.join(missing)}. "
            f"Colonnes attendues : {', '.join(API_COLUMNS)}."
        )
    if frame.empty:
        raise CsvFormatError("Le fichier ne contient aucune mesure.")
    optional = [LOAD_TYPE] if LOAD_TYPE in frame.columns else []
    frame = frame[[*API_COLUMNS, *optional]].copy()
    try:
        frame[TIMESTAMP] = pd.to_datetime(frame[TIMESTAMP])
    except (ValueError, TypeError) as exc:
        raise CsvFormatError(
            "La colonne timestamp contient des dates illisibles "
            "(format attendu : 2018-12-31 07:00:00)."
        ) from exc
    empty_rows = frame.index[frame[list(API_COLUMNS)].isna().any(axis=1)]
    if len(empty_rows):
        raise CsvFormatError(
            f"Valeurs manquantes à la ligne {empty_rows[0] + 2} du fichier "
            "(la ligne 1 est l'en-tête)."
        )
    return frame


def to_observations(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convertit les mesures en liste JSON pour l'API (simple conversion).

    Args:
        frame: Mesures lues par :func:`read_measurements`.

    Returns:
        Une observation par ligne, horodatage au format ISO 8601.
    """
    records = []
    for row in frame[list(API_COLUMNS)].itertuples(index=False):
        values = row._asdict()
        values[TIMESTAMP] = pd.Timestamp(values[TIMESTAMP]).isoformat()
        records.append(
            {k: (v if k == TIMESTAMP else float(v)) for k, v in values.items()}
        )
    return records


def compare_with_actuals(
    predictions: list[dict[str, Any]], measurements: pd.DataFrame
) -> pd.DataFrame:
    """Associe chaque prévision à la consommation réelle de l'instant prévu.

    Args:
        predictions: Prévisions renvoyées par ``/predict/batch``.
        measurements: Mesures envoyées (contiennent le réel du passé).

    Returns:
        Colonnes ``instant`` (instant prévu), ``prevu`` et ``reel`` (``NaN``
        si l'instant prévu est après la dernière mesure du fichier).
    """
    forecast = pd.DataFrame(
        {
            "instant": pd.to_datetime([p["target_timestamp"] for p in predictions]),
            "prevu": [float(p["prediction_kwh"]) for p in predictions],
        }
    )
    actual = measurements.set_index(TIMESTAMP)[USAGE]
    forecast["reel"] = forecast["instant"].map(actual)
    return forecast


def error_metrics(comparison: pd.DataFrame) -> dict[str, float] | None:
    """Calcule MAE et RMSE sur les instants dont le réel est connu.

    Args:
        comparison: Tableau de :func:`compare_with_actuals`.

    Returns:
        ``mae``, ``rmse`` et ``n`` (points comparés), ou ``None`` sans réel.
    """
    known = comparison.dropna(subset=["reel"])
    if known.empty:
        return None
    errors = known["prevu"].to_numpy() - known["reel"].to_numpy()
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "n": int(len(known)),
    }


def format_kwh(value: float) -> str:
    """Formate une énergie à la française (« 5,97 kWh »)."""
    return f"{value:,.2f} kWh".replace(",", " ").replace(".", ",")
