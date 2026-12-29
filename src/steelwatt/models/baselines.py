"""Référence métier : persistance naïve (dans 1 h, même consommation qu'à présent)."""

import numpy as np
import pandas as pd

from steelwatt.features.build import CURRENT_USAGE


class Persistence:
    def fit(self, X: pd.DataFrame, y=None):
        if CURRENT_USAGE not in X.columns:
            raise KeyError(f"Colonne absente : {CURRENT_USAGE}")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[CURRENT_USAGE].to_numpy(dtype=float)
