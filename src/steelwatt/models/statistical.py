"""Baseline statistique : ARIMA avec saisonnalités en termes de Fourier.

La consommation a deux cycles : la journée (96 pas) et la semaine (672 pas).
Un SARIMA classique avec une saison de 96 pas est très lent à estimer sur
23 000 points et ne gère qu'un seul cycle. On décrit donc les deux cycles par
des sinus et cosinus de l'heure et du jour (termes de Fourier, connus à
l'avance), et un petit ARIMA modélise l'écart restant à court terme :

    y_t = x_t · β + u_t,  avec u_t un ARMA(p, q)

La prévision à t + h vaut ``x_{t+h} · β + (prévision ARMA de u à h pas)``.
Les paramètres sont estimés une seule fois sur l'entraînement ; ensuite, le
filtre de Kalman relit les observations passées pour mettre à jour l'état,
sans jamais réestimer ni regarder le futur.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from statsmodels.tsa.statespace.sarimax import SARIMAX

from steelwatt.data.validate import SECONDS_PER_DAY, STEP
from steelwatt.features.build import CURRENT_USAGE, TARGET_TIMESTAMP, TIMESTAMP
from steelwatt.models.context import check_regular

SECONDS_PER_WEEK: int = 7 * SECONDS_PER_DAY


def fourier_terms(
    timestamps: pd.Series, daily_order: int, weekly_order: int
) -> np.ndarray:
    """Construit la constante et les termes de Fourier journaliers et hebdo.

    Ces variables ne dépendent que du calendrier : elles sont connues pour
    n'importe quel instant futur, sans fuite d'information.

    Args:
        timestamps: Horodatages.
        daily_order: Nombre d'harmoniques du cycle journalier.
        weekly_order: Nombre d'harmoniques du cycle hebdomadaire.

    Returns:
        Une matrice ``(n, 1 + 2 * (daily_order + weekly_order))``.
    """
    ts = pd.to_datetime(timestamps)
    sec_day = (ts.dt.hour * 3600 + ts.dt.minute * 60 + ts.dt.second).to_numpy(float)
    sec_week = ts.dt.day_of_week.to_numpy(float) * SECONDS_PER_DAY + sec_day
    columns = [np.ones(len(ts))]
    for seconds, period, order in (
        (sec_day, SECONDS_PER_DAY, daily_order),
        (sec_week, SECONDS_PER_WEEK, weekly_order),
    ):
        for k in range(1, order + 1):
            angle = 2 * np.pi * k * seconds / period
            columns += [np.sin(angle), np.cos(angle)]
    return np.column_stack(columns)


class ArimaFourierForecaster(BaseEstimator):
    """ARIMA(p, d, q) avec régresseurs de Fourier, prévision à l'horizon fixé.

    Args:
        order: Ordre ``(p, d, q)`` de l'ARIMA sur l'écart aux saisonnalités.
        daily_order: Harmoniques du cycle journalier.
        weekly_order: Harmoniques du cycle hebdomadaire.
        context: Lignes passées relues par le filtre avant la première
            prévision (672 = une semaine).
        maxiter: Itérations maximales de l'optimiseur.
    """

    def __init__(
        self,
        order: tuple[int, int, int] | list[int] = (2, 0, 1),
        daily_order: int = 4,
        weekly_order: int = 3,
        context: int = 672,
        maxiter: int = 50,
    ) -> None:
        self.order = order
        self.daily_order = daily_order
        self.weekly_order = weekly_order
        self.context = context
        self.maxiter = maxiter

    @property
    def requires_context(self) -> int:
        """Nombre de lignes passées à fournir avant la période à prévoir."""
        return self.context

    @property
    def input_columns(self) -> list[str]:
        """Colonnes lues par le modèle."""
        return [TIMESTAMP, TARGET_TIMESTAMP, CURRENT_USAGE]

    def _model(self, frame: pd.DataFrame) -> SARIMAX:
        """Construit le modèle espace d'états sur une suite de lignes."""
        return SARIMAX(
            frame[CURRENT_USAGE].to_numpy(float),
            exog=fourier_terms(frame[TIMESTAMP], self.daily_order, self.weekly_order),
            order=tuple(self.order),
            trend="n",
        )

    def fit(self, train: pd.DataFrame, y: Any = None) -> ArimaFourierForecaster:
        """Estime les paramètres sur la série de consommation d'entraînement.

        Args:
            train: Lignes d'entraînement consécutives.
            y: Ignoré (la série est lue dans ``Usage_kWh``).

        Returns:
            Le modèle entraîné.
        """
        check_regular(train)
        result = self._model(train).fit(disp=False, maxiter=self.maxiter)
        self.params_ = np.asarray(result.params, dtype=float)
        self.aic_ = float(result.aic)
        gap = pd.to_datetime(train[TARGET_TIMESTAMP]) - pd.to_datetime(train[TIMESTAMP])
        self.horizon_ = int(gap.iloc[0] / STEP)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Prévoit la consommation à ``t + horizon`` pour chaque ligne *t*.

        Le filtre de Kalman parcourt les lignes dans l'ordre : l'état à *t*
        ne dépend que des observations jusqu'à *t*.

        Args:
            frame: Lignes consécutives (contexte passé puis période à prévoir).

        Returns:
            Une prévision par ligne.
        """
        check_regular(frame)
        model = self._model(frame)
        filtered = model.filter(self.params_).filter_results.filtered_state
        design = model.ssm["design"].reshape(1, -1)
        transition = np.linalg.matrix_power(
            model.ssm["transition"].reshape(model.k_states, model.k_states),
            self.horizon_,
        )
        arma_part = (design @ transition @ filtered).ravel()
        exog_future = fourier_terms(
            frame[TARGET_TIMESTAMP], self.daily_order, self.weekly_order
        )
        beta = self.params_[: exog_future.shape[1]]
        return exog_future @ beta + arma_part
