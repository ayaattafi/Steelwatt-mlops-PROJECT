"""Étape DVC ``featurize`` : construit les features et la cible à t + 1 h.

Chaque ligne correspond à un instant t. Les features n'utilisent que ce qui est
connu à t (mesures courantes, retards, moyenne glissante, calendrier) et la
cible est la consommation ``horizon`` pas de 15 min plus tard.

    python -m steelwatt.features.build
"""

import argparse
from pathlib import Path

import pandas as pd

from steelwatt.data.validate import SECONDS_PER_DAY, STEP, parse_timestamps
from steelwatt.params import load_params

DEFAULT_INPUT = Path("data/raw/steel_industry_data.csv")
DEFAULT_OUTPUT = Path("data/processed/features.parquet")

TIMESTAMP = "timestamp"
TARGET_TIMESTAMP = "target_timestamp"
TARGET = "Usage_kWh_t+1h"
CURRENT_USAGE = "Usage_kWh"
ELECTRICAL_COLUMNS = [
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
]
CALENDAR_CATEGORICALS = ["WeekStatus", "Day_of_week"]


def get_feature_columns(lags: list, rolling_window: int, use_load_type: bool):
    """Renvoie (features numériques, features catégorielles)."""
    numeric = [CURRENT_USAGE]
    for lag in lags:
        numeric.append(f"lag_{lag}")
    numeric.append(f"rolling_mean_{rolling_window}")
    numeric += ELECTRICAL_COLUMNS + ["NSM", "NSM_target"]
    categorical = list(CALENDAR_CATEGORICALS)
    if use_load_type:
        categorical.append("Load_Type")
    return numeric, categorical


def check_regular(frame: pd.DataFrame):
    """Vérifie que les lignes se suivent toutes au pas de 15 min."""
    gaps = pd.to_datetime(frame[TIMESTAMP]).diff().dropna()
    if not (gaps == STEP).all():
        raise ValueError("La série doit avoir un pas régulier de 15 min")


def calendar_columns(timestamps: pd.Series) -> pd.DataFrame:
    """Recalcule NSM, WeekStatus et Day_of_week depuis l'horodatage."""
    ts = pd.to_datetime(timestamps).reset_index(drop=True)
    # L'intervalle 23:45 -> 00:00 appartient à la journée qui se termine.
    day = ts - pd.Timedelta(minutes=1)
    return pd.DataFrame(
        {
            "NSM": (ts - ts.dt.normalize()).dt.total_seconds().astype(int),
            "WeekStatus": day.dt.day_of_week.ge(5).map(
                {True: "Weekend", False: "Weekday"}
            ),
            "Day_of_week": day.dt.day_name(),
        }
    )


def compute_features(
    df: pd.DataFrame, horizon: int, lags: list, rolling_window: int, use_load_type: bool
) -> pd.DataFrame:
    """Features de chaque ligne (sans la cible), pour l'entraînement et l'API."""
    check_regular(df)
    usage = df[CURRENT_USAGE]
    numeric, categorical = get_feature_columns(lags, rolling_window, use_load_type)

    out = pd.DataFrame({TIMESTAMP: df[TIMESTAMP], CURRENT_USAGE: usage})
    for lag in lags:
        out[f"lag_{lag}"] = usage.shift(lag)
    out[f"rolling_mean_{rolling_window}"] = usage.rolling(rolling_window).mean()
    for col in ELECTRICAL_COLUMNS:
        out[col] = df[col]
    out["NSM"] = df["NSM"].astype(float)
    # Heure de la cible : connue à l'avance, elle ne dépend que du calendrier.
    seconds_ahead = horizon * int(STEP.total_seconds())
    out["NSM_target"] = ((df["NSM"] + seconds_ahead) % SECONDS_PER_DAY).astype(float)
    for col in categorical:
        out[col] = df[col]
    out[TARGET_TIMESTAMP] = df[TIMESTAMP] + horizon * STEP
    return out[[TIMESTAMP, TARGET_TIMESTAMP] + numeric + categorical]


def build_features(
    raw: pd.DataFrame,
    horizon: int,
    lags: list,
    rolling_window: int,
    use_load_type: bool,
) -> pd.DataFrame:
    """Table complète features + cible à partir du CSV brut."""
    df = raw.copy()
    df[TIMESTAMP] = parse_timestamps(df["date"])
    df = df.sort_values(TIMESTAMP).reset_index(drop=True)
    out = compute_features(df, horizon, lags, rolling_window, use_load_type)
    out[TARGET] = df[CURRENT_USAGE].shift(-horizon)
    # Les premières lignes n'ont pas de retards, les dernières pas de cible.
    return out.dropna().reset_index(drop=True)


def featurize_file(
    input_path=DEFAULT_INPUT, output_path=DEFAULT_OUTPUT, params_path="params.yaml"
):
    p = load_params(params_path)["features"]
    features = build_features(
        pd.read_csv(input_path),
        p["horizon"],
        p["lags"],
        p["rolling_window"],
        p["use_load_type"],
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(output_path, index=False)
    print(f"Features écrites : {output_path} ({len(features)} lignes)")
    return features


def main(argv=None):
    parser = argparse.ArgumentParser(description="Construit les features.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args(argv)
    featurize_file(args.input, args.output, args.params)


if __name__ == "__main__":
    main()
