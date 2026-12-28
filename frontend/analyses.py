"""Calculs du tableau de bord, sans affichage (testables simplement).

Ces fonctions ne font que résumer des mesures réelles ou des prévisions déjà
renvoyées par l'API : aucune prévision n'est calculée ici.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from mesures import TIMESTAMP, USAGE

# En dessous de 1 kWh / 15 min (usine quasi à l'arrêt), une variation en %
# n'a pas de sens : 0,1 → 0,3 kWh ferait « +200 % ».
MIN_BASE_FOR_PERCENT: float = 1.0


@dataclass(frozen=True)
class Reading:
    """Une valeur horodatée (kWh / 15 min)."""

    timestamp: pd.Timestamp
    value: float


@dataclass(frozen=True)
class Variation:
    """Écart entre la prévision et la dernière mesure."""

    delta_kwh: float
    delta_pct: float | None  # None si la base est trop faible


def latest_reading(measurements: pd.DataFrame) -> Reading:
    """Dernière mesure réelle."""
    last = measurements.iloc[-1]
    return Reading(pd.Timestamp(last[TIMESTAMP]), float(last[USAGE]))


def last_hours(measurements: pd.DataFrame, hours: int) -> pd.DataFrame:
    """Mesures des ``hours`` dernières heures (fin incluse)."""
    end = measurements[TIMESTAMP].iloc[-1]
    return measurements[measurements[TIMESTAMP] > end - pd.Timedelta(hours=hours)]


def peak(measurements: pd.DataFrame, hours: int = 24) -> Reading:
    """Pic réel des ``hours`` dernières heures (premier en cas d'égalité)."""
    window = last_hours(measurements, hours)
    row = window.loc[window[USAGE].idxmax()]
    return Reading(pd.Timestamp(row[TIMESTAMP]), float(row[USAGE]))


def variation(current: float, forecast: float) -> Variation:
    """Variation prévue par rapport à la dernière mesure."""
    delta = forecast - current
    pct = 100 * delta / current if current >= MIN_BASE_FOR_PERCENT else None
    return Variation(delta, pct)


def period_label(measurements: pd.DataFrame) -> str:
    """Période couverte, ex. « 03/12/2018 00:15 → 31/12/2018 00:00 »."""
    first, last = measurements[TIMESTAMP].iloc[[0, -1]]
    return f"{first:%d/%m/%Y %H:%M} → {last:%d/%m/%Y %H:%M}"
