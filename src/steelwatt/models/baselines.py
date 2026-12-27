"""Référence métier : persistance naïve."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from steelwatt.features.build import CURRENT_USAGE


class PersistenceRegressor(RegressorMixin, BaseEstimator):
    """Prévoit que la consommation dans 1 h sera égale à la consommation actuelle.

    Args:
        column: Colonne contenant la consommation de l'intervalle courant.
    """

    def __init__(self, column: str = CURRENT_USAGE) -> None:
        self.column = column

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> PersistenceRegressor:
        """N'apprend rien : la persistance n'a pas de paramètre.

        Args:
            X: Features (doit contenir ``column``).
            y: Cible, ignorée.

        Returns:
            L'estimateur lui-même.
        """
        if self.column not in X.columns:
            raise KeyError(f"Colonne absente : {self.column}")
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Renvoie la consommation actuelle comme prévision.

        Args:
            X: Features (doit contenir ``column``).

        Returns:
            Les prévisions.
        """
        return X[self.column].to_numpy(dtype=float)
