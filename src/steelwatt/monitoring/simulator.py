"""Injection de dérive dans un lot de production (scénario du synopsis)."""

import pandas as pd

from steelwatt.features.build import CURRENT_USAGE, ELECTRICAL_COLUMNS, TARGET

INTENSITIES = {"none": 0.0, "low": 0.1, "moderate": 0.25, "critical": 0.5}
LAGGING_REACTIVE = ELECTRICAL_COLUMNS[0]
LAGGING_POWER_FACTOR = ELECTRICAL_COLUMNS[2]


class DriftSimulator:
    """Vieillissement des condensateurs et hausse de charge, d'intensité réglable."""

    def __init__(self, intensity: str = "none"):
        if intensity not in INTENSITIES:
            raise ValueError(f"Intensité inconnue : {intensity}")
        self.intensity = intensity
        self.k = INTENSITIES[intensity]

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Renvoie une copie du lot avec les grandeurs décalées."""
        out = frame.copy()
        usage = []
        for c in out.columns:
            if c in (CURRENT_USAGE, TARGET) or c.startswith(("lag_", "rolling_mean_")):
                usage.append(c)
        out[usage] = out[usage] * (1 + self.k)
        out[LAGGING_REACTIVE] = out[LAGGING_REACTIVE] * (1 + 2 * self.k)
        power_factor = out[LAGGING_POWER_FACTOR] * (1 - self.k / 2)
        out[LAGGING_POWER_FACTOR] = power_factor.clip(0, 100)
        return out
