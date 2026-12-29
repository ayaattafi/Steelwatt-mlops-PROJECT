"""Flux de production simulé : un jour de mesures (nov. – déc.) envoyé à l'API."""

from pathlib import Path

import httpx
import pandas as pd

from steelwatt.api.service import FIELD_TO_COLUMN
from steelwatt.data.validate import STEP
from steelwatt.features.build import TARGET_TIMESTAMP, TIMESTAMP
from steelwatt.monitoring.simulator import DriftSimulator

ROWS_PER_DAY = int(pd.Timedelta(days=1) / STEP)
COLUMN_TO_FIELD = {column: field for field, column in FIELD_TO_COLUMN.items()}


def to_observations(frame: pd.DataFrame) -> list:
    """Convertit des lignes de features en observations JSON pour l'API."""
    obs = frame[[TIMESTAMP, *COLUMN_TO_FIELD]].rename(columns=COLUMN_TO_FIELD)
    obs[TIMESTAMP] = obs[TIMESTAMP].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return obs.to_dict("records")


def next_day(production_dir: Path) -> int:
    """Index du prochain jour à produire (un fichier Parquet par jour déjà traité)."""
    return len(list(Path(production_dir).glob("*.parquet")))


def run_production_day(
    data_dir: Path, production_dir: Path, client: httpx.Client, intensity: str = "none"
) -> Path:
    """Envoie le jour suivant de la période de production à l'API et archive le lot."""
    val = pd.read_parquet(Path(data_dir) / "val.parquet")
    prod = pd.read_parquet(Path(data_dir) / "prod.parquet")
    frames = pd.concat([val, prod], ignore_index=True)
    start = len(val) + next_day(production_dir) * ROWS_PER_DAY
    if start + ROWS_PER_DAY > len(frames):
        raise ValueError("Période de production épuisée.")

    # L'API a besoin d'un peu de passé avant la première prévision du jour.
    info = client.get("/model-info")
    info.raise_for_status()
    required = info.json()["required_observations"]
    window = frames.iloc[start - required + 1 : start + ROWS_PER_DAY]
    window = DriftSimulator(intensity).apply(window)
    response = client.post(
        "/predict/batch", json={"observations": to_observations(window)}
    )
    response.raise_for_status()

    batch = window.tail(ROWS_PER_DAY).reset_index(drop=True)
    batch["prediction"] = [p["prediction_kwh"] for p in response.json()["predictions"]]
    production_dir = Path(production_dir)
    production_dir.mkdir(parents=True, exist_ok=True)
    path = production_dir / f"{batch[TARGET_TIMESTAMP].iloc[0]:%Y-%m-%d}.parquet"
    batch.to_parquet(path, index=False)
    return path
