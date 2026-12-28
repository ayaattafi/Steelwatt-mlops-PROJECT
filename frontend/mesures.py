"""Lecture du CSV de mesures et comparaison des prévisions avec le réel."""

from __future__ import annotations

from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd

EXAMPLE_CSV: Path = Path(__file__).parent / "exemple_mesures.csv"
DASHBOARD_EXAMPLE_CSV: Path = Path(__file__).parent / "exemple_tableau_de_bord.csv"
TIMESTAMP: str = "timestamp"
USAGE: str = "usage_kwh"
LOAD_TYPE: str = "load_type"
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
    """Lit et vérifie un CSV de mesures au pas de 15 min."""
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
    """Convertit les mesures en liste JSON pour l'API, sans aucun calcul."""
    obs = frame[list(API_COLUMNS)].astype({c: float for c in API_COLUMNS[1:]})
    obs[TIMESTAMP] = obs[TIMESTAMP].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return obs.to_dict("records")


def compare_with_actuals(
    predictions: list[dict[str, Any]], measurements: pd.DataFrame
) -> pd.DataFrame:
    """Associe chaque prévision au réel de l'instant prévu (``NaN`` s'il est futur)."""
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
    """MAE, RMSE et nombre de points sur les instants dont le réel est connu."""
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
