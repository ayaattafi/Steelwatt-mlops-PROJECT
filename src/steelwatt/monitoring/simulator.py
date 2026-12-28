"""Injection de dérive dans un lot de production (scénario du synopsis)."""

from __future__ import annotations

import pandas as pd

from steelwatt.features.build import CURRENT_USAGE, ELECTRICAL_COLUMNS, TARGET

INTENSITIES: dict[str, float] = {
    "none": 0.0,
    "low": 0.1,
    "moderate": 0.25,
    "critical": 0.5,
}
LAGGING_REACTIVE, _, LAGGING_POWER_FACTOR, _ = ELECTRICAL_COLUMNS


class DriftSimulator:
    """Vieillissement des condensateurs et hausse de charge, d'intensité réglable."""

    def __init__(self, intensity: str = "none") -> None:
        if intensity not in INTENSITIES:
            raise ValueError(f"Intensité inconnue : {intensity}")
        self.intensity = intensity
        self.k = INTENSITIES[intensity]

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Renvoie une copie du lot avec les grandeurs décalées."""
        out = frame.copy()
        usage = [
            c
            for c in out.columns
            if c in (CURRENT_USAGE, TARGET) or c.startswith(("lag_", "rolling_mean_"))
        ]
        out[usage] = out[usage] * (1 + self.k)
        out[LAGGING_REACTIVE] = out[LAGGING_REACTIVE] * (1 + 2 * self.k)
        out[LAGGING_POWER_FACTOR] = (out[LAGGING_POWER_FACTOR] * (1 - self.k / 2)).clip(
            0, 100
        )
        return out
