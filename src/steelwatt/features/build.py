"""Construction des features et de la cible à t + 1 h (étape DVC ``featurize``).

Chaque ligne correspond à un instant de prévision *t*. Les features n'utilisent
que des valeurs connues à *t* (mesures de l'intervalle courant, retards,
moyenne glissante, calendrier) et la cible est la consommation de l'intervalle
situé ``horizon`` pas plus tard. Les retards sont calculés sur la série
complète, avant le découpage temporel.

Usage ::

    python -m steelwatt.features.build [--input ...] [--output ...]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from steelwatt.data.validate import SECONDS_PER_DAY, STEP, parse_timestamps
from steelwatt.params import DEFAULT_PARAMS, load_params

logger = logging.getLogger(__name__)

DEFAULT_INPUT: Path = Path("data/raw/steel_industry_data.csv")
DEFAULT_OUTPUT: Path = Path("data/processed/features.parquet")

TIMESTAMP: str = "timestamp"
TARGET_TIMESTAMP: str = "target_timestamp"
TARGET: str = "Usage_kWh_t+1h"
CURRENT_USAGE: str = "Usage_kWh"

ELECTRICAL_COLUMNS: tuple[str, ...] = (
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
)
CALENDAR_CATEGORICALS: tuple[str, ...] = ("WeekStatus", "Day_of_week")


def get_feature_columns(
    lags: list[int], rolling_window: int, use_load_type: bool
) -> tuple[list[str], list[str]]:
    """Renvoie les noms des features numériques et catégorielles.

    Args:
        lags: Retards (en pas de 15 min) à inclure.
        rolling_window: Taille de la moyenne glissante (en pas).
        use_load_type: Inclure ``Load_Type`` parmi les catégorielles.

    Returns:
        Le couple (features numériques, features catégorielles).
    """
    numeric = [
        CURRENT_USAGE,
        *(f"lag_{lag}" for lag in lags),
        f"rolling_mean_{rolling_window}",
        *ELECTRICAL_COLUMNS,
        "NSM",
        "NSM_target",
    ]
    categorical = list(CALENDAR_CATEGORICALS)
    if use_load_type:
        categorical.append("Load_Type")
    return numeric, categorical


def build_features(
    raw: pd.DataFrame,
    horizon: int,
    lags: list[int],
    rolling_window: int,
    use_load_type: bool,
) -> pd.DataFrame:
    """Construit la table de features et la cible à partir du dataset brut.

    Args:
        raw: Dataset brut validé (colonnes UCI d'origine).
        horizon: Nombre de pas de 15 min entre l'instant de prévision et la cible.
        lags: Retards de ``Usage_kWh`` à calculer (en pas).
        rolling_window: Taille de la moyenne glissante de ``Usage_kWh`` (en pas).
        use_load_type: Conserver ``Load_Type`` comme feature.

    Returns:
        Une ligne par instant de prévision, sans valeur manquante, avec
        l'horodatage de la prévision, celui de la cible, les features et la cible.

    Raises:
        ValueError: Si la série n'a pas un pas régulier de 15 min.
    """
    df = raw.copy()
    df[TIMESTAMP] = parse_timestamps(df["date"])
    df = df.sort_values(TIMESTAMP).reset_index(drop=True)
    out = compute_features(df, horizon, lags, rolling_window, use_load_type)
    out[TARGET] = df[CURRENT_USAGE].shift(-horizon)

    out = out.dropna().reset_index(drop=True)
    numeric, categorical = get_feature_columns(lags, rolling_window, use_load_type)
    ordered = [TIMESTAMP, TARGET_TIMESTAMP, *numeric, *categorical, TARGET]
    return out[ordered]


def calendar_columns(timestamps: pd.Series) -> pd.DataFrame:
    """Recalcule ``NSM``, ``WeekStatus`` et ``Day_of_week`` depuis l'horodatage.

    Convention du dataset : l'horodatage marque la **fin** de l'intervalle, et
    l'intervalle 23:45 → 00:00 appartient à la journée qui se termine. Le jour
    est donc celui de « horodatage − 1 minute ». Vérifié sur les 35 040 lignes.

    Args:
        timestamps: Horodatages de fin d'intervalle.

    Returns:
        Les trois colonnes calendaires, au format du dataset brut.
    """
    ts = pd.to_datetime(timestamps).reset_index(drop=True)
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
    df: pd.DataFrame,
    horizon: int,
    lags: list[int],
    rolling_window: int,
    use_load_type: bool,
) -> pd.DataFrame:
    """Calcule les features de chaque ligne, sans la cible.

    Fonction partagée par l'entraînement et l'API : les features servies en
    production sont ainsi calculées exactement comme à l'entraînement. Les
    premières lignes ont des retards manquants (``NaN``).

    Args:
        df: Observations triées avec ``timestamp`` et les colonnes brutes.
        horizon: Nombre de pas de 15 min entre l'instant de prévision et la cible.
        lags: Retards de ``Usage_kWh`` à calculer (en pas).
        rolling_window: Taille de la moyenne glissante de ``Usage_kWh`` (en pas).
        use_load_type: Conserver ``Load_Type`` comme feature.

    Returns:
        Les horodatages et les features, une ligne par observation.

    Raises:
        ValueError: Si la série n'a pas un pas régulier de 15 min.
    """
    steps = df[TIMESTAMP].diff().dropna()
    if not (steps == STEP).all():
        raise ValueError("La série doit avoir un pas régulier de 15 min")

    usage = df[CURRENT_USAGE]
    numeric, categorical = get_feature_columns(lags, rolling_window, use_load_type)
    out = pd.DataFrame({TIMESTAMP: df[TIMESTAMP], CURRENT_USAGE: usage})
    for lag in lags:
        out[f"lag_{lag}"] = usage.shift(lag)
    out[f"rolling_mean_{rolling_window}"] = usage.rolling(rolling_window).mean()
    for col in ELECTRICAL_COLUMNS:
        out[col] = df[col]
    # Stockés en float : le schéma MLflow accepte ainsi des valeurs manquantes.
    out["NSM"] = df["NSM"].astype(float)
    # Heure de la cible : connue à l'avance, elle ne dépend que du calendrier.
    step_seconds = int(STEP.total_seconds())
    out["NSM_target"] = ((df["NSM"] + horizon * step_seconds) % SECONDS_PER_DAY).astype(
        float
    )
    for col in categorical:
        out[col] = df[col]
    out[TARGET_TIMESTAMP] = df[TIMESTAMP] + horizon * STEP
    return out[[TIMESTAMP, TARGET_TIMESTAMP, *numeric, *categorical]]


def featurize_file(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    params_path: Path = DEFAULT_PARAMS,
) -> pd.DataFrame:
    """Lit le CSV brut, construit les features et les écrit en Parquet.

    Args:
        input_path: CSV brut validé.
        output_path: Fichier Parquet de sortie.
        params_path: Fichier ``params.yaml``.

    Returns:
        La table de features écrite.
    """
    params = load_params(params_path)["features"]
    features = build_features(
        pd.read_csv(input_path),
        horizon=params["horizon"],
        lags=params["lags"],
        rolling_window=params["rolling_window"],
        use_load_type=params["use_load_type"],
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(output_path, index=False)
    logger.info(
        "Features écrites : %s (%d lignes, %d colonnes)",
        output_path,
        len(features),
        features.shape[1],
    )
    return features


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Analyse les arguments de la ligne de commande.

    Args:
        argv: Liste d'arguments (``None`` = ``sys.argv``).

    Returns:
        Les arguments analysés.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée CLI de l'étape ``featurize``.

    Args:
        argv: Liste d'arguments (``None`` = ``sys.argv``).
    """
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s"
    )
    args = parse_args(argv)
    featurize_file(args.input, args.output, args.params)


if __name__ == "__main__":
    main()
