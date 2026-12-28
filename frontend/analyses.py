"""Calculs du tableau de bord, sans affichage (testables simplement).

Ces fonctions ne font que résumer des mesures réelles ou des prévisions déjà
renvoyées par l'API : aucune prévision n'est calculée ici.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from mesures import LOAD_TYPE, TIMESTAMP, USAGE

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


# --- Seuil d'alerte ------------------------------------------------------------

NORMAL: str = "Normal"
ATTENTION: str = "Attention"
ALERT: str = "Alerte"
# « Attention » à partir de 80 % du seuil : laisse le temps de réagir.
ATTENTION_RATIO: float = 0.8
DEFAULT_THRESHOLD_QUANTILE: float = 0.9


def alert_level(value: float, threshold: float) -> str:
    """Niveau d'une consommation par rapport au seuil d'alerte."""
    if value >= threshold:
        return ALERT
    if value >= ATTENTION_RATIO * threshold:
        return ATTENTION
    return NORMAL


def default_threshold(measurements: pd.DataFrame) -> float:
    """Seuil proposé : 90e centile du réel, arrondi aux 5 kWh supérieurs.

    Seuls 10 % des quarts d'heure observés le dépassent.
    """
    value = float(measurements[USAGE].quantile(DEFAULT_THRESHOLD_QUANTILE))
    return max(5.0, 5.0 * -(-value // 5))


@dataclass(frozen=True)
class Exceedances:
    """Dépassements du seuil sur une période, comparés aux prévisions."""

    actual: int  # quarts d'heure réels au-dessus du seuil
    anticipated: int  # ... dont la prévision faite avant les annonçait
    false_alarms: int  # prévisions au-dessus du seuil, réel en dessous
    compared: int  # quarts d'heure ayant à la fois réel et prévision


def exceedances(
    measurements: pd.DataFrame,
    forecasts: pd.DataFrame,
    threshold: float,
    hours: int = 24 * 7,
) -> Exceedances:
    """Compte les dépassements réels et ceux annoncés par les prévisions."""
    window = last_hours(measurements, hours)
    joined = window.merge(
        forecasts, left_on=TIMESTAMP, right_on="target_timestamp", how="inner"
    )
    real_over = joined[USAGE] >= threshold
    forecast_over = joined["prediction_kwh"] >= threshold
    return Exceedances(
        actual=int((window[USAGE] >= threshold).sum()),
        anticipated=int((real_over & forecast_over).sum()),
        false_alarms=int((~real_over & forecast_over).sum()),
        compared=len(joined),
    )


# --- Analyse d'une journée -----------------------------------------------------


def day_label(day: pd.Timestamp) -> str:
    """Jour lisible, ex. « mer. 19/12/2018 »."""
    return f"{DAY_NAMES[day.day_of_week]} {day:%d/%m/%Y}"


def complete_days(measurements: pd.DataFrame) -> list[pd.Timestamp]:
    """Jours dont les 96 quarts d'heure sont présents, du plus ancien au récent."""
    start = interval_start(measurements[TIMESTAMP]).dt.normalize()
    counts = start.value_counts()
    return sorted(counts[counts == STEPS_PER_DAY].index)


def day_positions(measurements: pd.DataFrame, day: pd.Timestamp) -> tuple[int, int]:
    """Positions (première, dernière) des mesures du jour ``day``."""
    start = interval_start(measurements[TIMESTAMP]).dt.normalize()
    positions = (start == day).to_numpy().nonzero()[0]
    return int(positions[0]), int(positions[-1])


def day_comparison(
    measurements: pd.DataFrame, forecasts: pd.DataFrame, day: pd.Timestamp
) -> pd.DataFrame:
    """Réel et prévu pour chaque quart d'heure du jour.

    Returns:
        Colonnes ``timestamp``, ``reel``, ``prevu`` (``NaN`` sans prévision)
        et ``ecart`` (prévu - réel).
    """
    first, last = day_positions(measurements, day)
    day_rows = measurements.iloc[first : last + 1]
    predicted = forecasts.set_index("target_timestamp")["prediction_kwh"]
    result = pd.DataFrame(
        {
            TIMESTAMP: day_rows[TIMESTAMP].to_numpy(),
            "reel": day_rows[USAGE].to_numpy(dtype=float),
        }
    )
    result["prevu"] = result[TIMESTAMP].map(predicted).astype(float)
    result["ecart"] = result["prevu"] - result["reel"]
    return result


def errors_by_hour(comparison: pd.DataFrame) -> pd.DataFrame:
    """Écart moyen absolu par heure (début d'intervalle), heures 0 à 23."""
    known = comparison.dropna(subset=["prevu"])
    hours = interval_start(known[TIMESTAMP]).dt.hour
    mae = known["ecart"].abs().groupby(hours).mean()
    return pd.DataFrame({"hour": mae.index.astype(int), "mae": mae.to_numpy()})


def largest_gaps(comparison: pd.DataFrame, count: int = 5) -> pd.DataFrame:
    """Les ``count`` plus gros écarts absolus, du plus grand au plus petit."""
    known = comparison.dropna(subset=["prevu"])
    order = known["ecart"].abs().sort_values(ascending=False, kind="stable").index
    return known.loc[order[:count]]


def to_export(comparison: pd.DataFrame) -> bytes:
    """CSV de la journée pour un tableur français (« ; » et virgule décimale)."""
    table = comparison.rename(
        columns={
            TIMESTAMP: "horodatage",
            "reel": "reel_kwh",
            "prevu": "prevu_kwh",
            "ecart": "ecart_kwh",
        }
    )
    return table.to_csv(
        index=False,
        sep=";",
        decimal=",",
        float_format="%.3f",
        date_format="%Y-%m-%d %H:%M",
    ).encode("utf-8-sig")


# --- Analyse des habitudes de consommation -------------------------------------

LOAD_LABELS: dict[str, str] = {
    "Light_Load": "Charge légère",
    "Medium_Load": "Charge moyenne",
    "Maximum_Load": "Charge maximale",
}
NIGHT_HOURS: tuple[int, int] = (0, 6)  # veille : de 0 h à 6 h


def _complete(measurements: pd.DataFrame) -> pd.DataFrame:
    """Mesures des jours complets, avec jour, heure et jour de semaine."""
    start = interval_start(measurements[TIMESTAMP])
    frame = measurements.assign(
        day=start.dt.normalize(), hour=start.dt.hour, weekday=start.dt.day_of_week
    )
    counts = frame.groupby("day")[USAGE].transform("size")
    return frame[counts == STEPS_PER_DAY]


def weekday_hour_heatmap(measurements: pd.DataFrame) -> pd.DataFrame:
    """Énergie moyenne par heure (kWh) pour chaque jour de la semaine.

    Returns:
        Tableau 7 x 24 (lignes : lundi à dimanche, colonnes : heures 0 à 23),
        ``NaN`` pour un jour de semaine absent des données.
    """
    frame = _complete(measurements)
    hourly = frame.groupby(["day", "weekday", "hour"])[USAGE].sum().reset_index()
    table = hourly.groupby(["weekday", "hour"])[USAGE].mean().unstack("hour")
    return table.reindex(index=range(7), columns=range(24))


@dataclass(frozen=True)
class WeekSplit:
    """Énergie moyenne par jour, jours ouvrés contre week-end."""

    weekday_kwh: float | None
    weekend_kwh: float | None
    weekday_days: int
    weekend_days: int


def week_split(measurements: pd.DataFrame) -> WeekSplit:
    """Moyenne d'énergie par jour ouvré (lun.-ven.) et par jour de week-end."""
    frame = _complete(measurements)
    daily = frame.groupby(["day", "weekday"])[USAGE].sum().reset_index()
    weekend = daily["weekday"] >= 5
    return WeekSplit(
        float(daily.loc[~weekend, USAGE].mean()) if (~weekend).any() else None,
        float(daily.loc[weekend, USAGE].mean()) if weekend.any() else None,
        int((~weekend).sum()),
        int(weekend.sum()),
    )


def week_profiles(measurements: pd.DataFrame) -> pd.DataFrame:
    """Profil moyen d'une journée (kWh / 15 min) : ouvrée et week-end.

    Returns:
        Colonnes ``hour`` (0-23), ``semaine`` et ``weekend`` (``NaN`` si absent).
    """
    frame = _complete(measurements)
    weekend = frame["weekday"] >= 5
    result = pd.DataFrame({"hour": range(24)})
    for name, mask in (("semaine", ~weekend), ("weekend", weekend)):
        means = frame[mask].groupby("hour")[USAGE].mean()
        result[name] = result["hour"].map(means)
    return result


def night_base(measurements: pd.DataFrame) -> float | None:
    """Consommation moyenne de veille (0 h-6 h), en kWh / 15 min."""
    frame = _complete(measurements)
    night = frame[frame["hour"].between(NIGHT_HOURS[0], NIGHT_HOURS[1] - 1)]
    return float(night[USAGE].mean()) if not night.empty else None


def load_type_shares(measurements: pd.DataFrame) -> pd.DataFrame | None:
    """Part du temps et de l'énergie par type de charge.

    Returns:
        Colonnes ``label``, ``energy_kwh``, ``energy_share`` et ``time_share``
        (en %), de la charge légère à la maximale ; ``None`` si le fichier ne
        contient pas le type de charge.
    """
    if LOAD_TYPE not in measurements.columns:
        return None
    grouped = measurements.groupby(LOAD_TYPE)[USAGE].agg(["sum", "size"])
    grouped = grouped.reindex([k for k in LOAD_LABELS if k in grouped.index])
    total_energy = float(grouped["sum"].sum())
    energy_share = (
        100 * grouped["sum"] / total_energy if total_energy > 0 else grouped["sum"] * 0
    )
    return pd.DataFrame(
        {
            "label": [LOAD_LABELS[k] for k in grouped.index],
            "energy_kwh": grouped["sum"].to_numpy(),
            "energy_share": energy_share.to_numpy(),
            "time_share": (100 * grouped["size"] / grouped["size"].sum()).to_numpy(),
        }
    )


# --- Coût et CO2 (estimations à partir des hypothèses de l'utilisateur) --------


@dataclass(frozen=True)
class Tariff:
    """Tarif à deux plages : heures pleines ``[peak_start, peak_end)``, sinon creuses.

    Les prix sont saisis par l'utilisateur (par kWh).
    """

    peak_price: float
    offpeak_price: float
    peak_start: int
    peak_end: int

    def is_peak(self, hours: pd.Series) -> pd.Series:
        """Vrai pour les heures (début d'intervalle) en heures pleines."""
        return (hours >= self.peak_start) & (hours < self.peak_end)


def costs(measurements: pd.DataFrame, tariff: Tariff) -> pd.DataFrame:
    """Coût estimé de chaque quart d'heure.

    Returns:
        Colonnes ``timestamp``, ``day``, ``hour``, ``kwh``, ``peak`` (bool) et
        ``cost`` (énergie x prix de la plage horaire).
    """
    start = interval_start(measurements[TIMESTAMP])
    hours = start.dt.hour
    peak = tariff.is_peak(hours)
    kwh = measurements[USAGE].astype(float)
    price = peak.map({True: tariff.peak_price, False: tariff.offpeak_price})
    return pd.DataFrame(
        {
            TIMESTAMP: measurements[TIMESTAMP],
            "day": start.dt.normalize(),
            "hour": hours,
            "kwh": kwh,
            "peak": peak,
            "cost": kwh * price.astype(float),
        }
    )


def daily_costs(measurements: pd.DataFrame, tariff: Tariff) -> pd.DataFrame:
    """Coût estimé par jour, séparé en heures pleines et creuses.

    Returns:
        Colonnes ``day``, ``label``, ``peak_cost``, ``offpeak_cost``,
        ``total`` et ``complete`` (96 quarts d'heure présents).
    """
    detail = costs(measurements, tariff)
    detail["peak_cost"] = detail["cost"].where(detail["peak"], 0.0)
    grouped = detail.groupby("day").agg(
        peak_cost=("peak_cost", "sum"),
        total=("cost", "sum"),
        size=("cost", "size"),
    )
    result = pd.DataFrame(
        {
            "day": grouped.index,
            "peak_cost": grouped["peak_cost"].to_numpy(),
            "offpeak_cost": (grouped["total"] - grouped["peak_cost"]).to_numpy(),
            "total": grouped["total"].to_numpy(),
            "complete": (grouped["size"] == STEPS_PER_DAY).to_numpy(),
        }
    )
    result["label"] = [f"{DAY_NAMES[d.day_of_week]} {d:%d/%m}" for d in result["day"]]
    return result


def costliest_hours(
    measurements: pd.DataFrame, tariff: Tariff, count: int = 5
) -> pd.DataFrame:
    """Heures de la journée les plus coûteuses en moyenne (jours complets).

    Returns:
        Colonnes ``hour``, ``kwh`` (énergie moyenne de l'heure), ``cost``
        (coût moyen de l'heure) et ``peak``, du plus cher au moins cher.
    """
    detail = costs(measurements, tariff)
    sizes = detail.groupby("day")["kwh"].transform("size")
    detail = detail[sizes == STEPS_PER_DAY]
    per_day = detail.groupby(["day", "hour"]).agg(
        kwh=("kwh", "sum"), cost=("cost", "sum"), peak=("peak", "first")
    )
    means = per_day.groupby("hour").agg(
        kwh=("kwh", "mean"), cost=("cost", "mean"), peak=("peak", "first")
    )
    top = means.sort_values("cost", ascending=False, kind="stable").head(count)
    return top.reset_index()


def emissions_tonnes(kwh: float, factor_kg_per_kwh: float) -> float:
    """Émissions estimées (t CO2e) = énergie x facteur d'émission."""
    return kwh * factor_kg_per_kwh / 1000


# --- Page Modèle ---------------------------------------------------------------

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "Usage_kWh": "Consommation du dernier quart d'heure",
    "rolling_mean_4": "Consommation moyenne de la dernière heure",
    "Lagging_Current_Reactive.Power_kVarh": "Énergie réactive inductive (kVarh)",
    "Leading_Current_Reactive_Power_kVarh": "Énergie réactive capacitive (kVarh)",
    "Lagging_Current_Power_Factor": "Facteur de puissance inductif (%)",
    "Leading_Current_Power_Factor": "Facteur de puissance capacitif (%)",
    "NSM": "Heure de la dernière mesure (secondes depuis minuit)",
    "NSM_target": "Heure de l'instant prévu",
    "WeekStatus": "Jour ouvré ou week-end",
    "Day_of_week": "Jour de la semaine",
    "Load_Type": "Type de charge",
}


def describe_feature(name: str) -> str:
    """Explication simple d'une variable du modèle (nom brut si inconnue)."""
    if name in FEATURE_DESCRIPTIONS:
        return FEATURE_DESCRIPTIONS[name]
    if name.startswith("lag_") and name[4:].isdigit():
        minutes = int(name[4:]) * 15
        delay = f"{minutes // 60} h" if minutes % 60 == 0 else f"{minutes} min"
        return f"Consommation {delay} avant la dernière mesure"
    return name


def actual_vs_predicted(
    measurements: pd.DataFrame, forecasts: pd.DataFrame
) -> pd.DataFrame:
    """Paires (réel, prévu) pour les instants prévus dont le réel est connu.

    Returns:
        Colonnes ``timestamp``, ``reel`` et ``prevu``.
    """
    joined = measurements[[TIMESTAMP, USAGE]].merge(
        forecasts[["target_timestamp", "prediction_kwh"]],
        left_on=TIMESTAMP,
        right_on="target_timestamp",
        how="inner",
    )
    return pd.DataFrame(
        {
            TIMESTAMP: joined[TIMESTAMP],
            "reel": joined[USAGE].astype(float),
            "prevu": joined["prediction_kwh"].astype(float),
        }
    )
