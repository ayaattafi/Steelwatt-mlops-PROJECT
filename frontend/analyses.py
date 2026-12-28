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


# --- Constats calculés ---------------------------------------------------------

STEP = pd.Timedelta(minutes=15)
STEPS_PER_DAY: int = 96
DAY_NAMES: tuple[str, ...] = ("lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim.")


def interval_start(timestamps: pd.Series) -> pd.Series:
    """Début de l'intervalle mesuré.

    L'horodatage marque la fin de l'intervalle : 00:00 couvre 23:45-00:00.
    """
    return timestamps - STEP


def energy(measurements: pd.DataFrame) -> float:
    """Énergie totale en kWh (somme des quarts d'heure)."""
    return float(measurements[USAGE].sum())


@dataclass(frozen=True)
class Comparison:
    """Énergie d'une fenêtre comparée à la fenêtre précédente de même durée."""

    current_kwh: float
    previous_kwh: float | None  # None si l'historique est trop court
    change_pct: float | None


def energy_vs_previous(measurements: pd.DataFrame, hours: int = 24) -> Comparison:
    """Énergie des ``hours`` dernières heures et des ``hours`` précédentes."""
    end = measurements[TIMESTAMP].iloc[-1]
    span = pd.Timedelta(hours=hours)
    current = energy(measurements[measurements[TIMESTAMP] > end - span])
    before = measurements[
        (measurements[TIMESTAMP] > end - 2 * span)
        & (measurements[TIMESTAMP] <= end - span)
    ]
    if len(before) < hours * 4:  # fenêtre précédente incomplète
        return Comparison(current, None, None)
    previous = energy(before)
    pct = 100 * (current - previous) / previous if previous > 0 else None
    return Comparison(current, previous, pct)


@dataclass(frozen=True)
class Accuracy:
    """Écart entre prévisions de l'API et réel sur une fenêtre."""

    mae_kwh: float
    points: int


def recent_accuracy(
    measurements: pd.DataFrame, forecasts: pd.DataFrame, hours: int = 24
) -> Accuracy | None:
    """Écart moyen absolu prévu / réel sur les ``hours`` dernières heures.

    Seuls les instants prévus dont la mesure réelle est connue comptent.
    Renvoie ``None`` s'il n'y en a aucun.
    """
    window = last_hours(measurements, hours)
    joined = window.merge(
        forecasts, left_on=TIMESTAMP, right_on="target_timestamp", how="inner"
    )
    if joined.empty:
        return None
    mae = float((joined["prediction_kwh"] - joined[USAGE]).abs().mean())
    return Accuracy(mae, len(joined))


@dataclass(frozen=True)
class PeakHour:
    """Heure de la journée la plus chargée en moyenne."""

    hour: int
    mean_kwh: float
    days: int


def usual_peak_hour(measurements: pd.DataFrame) -> PeakHour | None:
    """Heure moyenne la plus chargée des jours de semaine (lundi-vendredi).

    Ne prend que les jours complets ; ``None`` s'il n'y en a aucun.
    """
    start = interval_start(measurements[TIMESTAMP])
    frame = pd.DataFrame(
        {"day": start.dt.normalize(), "hour": start.dt.hour, USAGE: measurements[USAGE]}
    )
    counts = frame.groupby("day")[USAGE].transform("size")
    weekday = frame["day"].dt.day_of_week < 5
    frame = frame[(counts == STEPS_PER_DAY) & weekday]
    if frame.empty:
        return None
    by_hour = frame.groupby("hour")[USAGE].mean()
    hour = int(by_hour.idxmax())
    return PeakHour(hour, float(by_hour[hour]), int(frame["day"].nunique()))


def daily_energy(measurements: pd.DataFrame, days: int = 7) -> pd.DataFrame:
    """Énergie réelle par jour sur les ``days`` derniers jours.

    Returns:
        Colonnes ``day`` (date), ``label`` (« jeu.<br>13/12 », sur deux
        lignes), ``energy_kwh`` et ``complete`` (vrai si les 96 quarts
        d'heure sont présents).
    """
    start = interval_start(measurements[TIMESTAMP]).dt.normalize()
    grouped = measurements.groupby(start)[USAGE].agg(["sum", "size"]).tail(days)
    result = pd.DataFrame(
        {
            "day": grouped.index,
            "energy_kwh": grouped["sum"].to_numpy(),
            "complete": (grouped["size"] == STEPS_PER_DAY).to_numpy(),
        }
    )
    result["label"] = [
        f"{DAY_NAMES[d.day_of_week]}<br>{d:%d/%m}" for d in result["day"]
    ]
    return result
