"""ARIMA avec saisonnalités de Fourier (modèle de série temporelle).

La consommation a deux cycles : la journée (96 pas) et la semaine (672 pas).
On les décrit par des sinus / cosinus connus à l'avance, et un petit ARIMA
modélise ce qui reste :  y_t = x_t · beta + u_t,  u_t ~ ARMA(p, q).
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from steelwatt.data.validate import SECONDS_PER_DAY, STEP
from steelwatt.features.build import (
    CURRENT_USAGE,
    TARGET_TIMESTAMP,
    TIMESTAMP,
    check_regular,
)

SECONDS_PER_WEEK = 7 * SECONDS_PER_DAY


def fourier_terms(
    timestamps: pd.Series, daily_order: int, weekly_order: int
) -> np.ndarray:
    """Colonnes : constante, puis sin/cos des cycles journalier et hebdomadaire."""
    ts = pd.to_datetime(timestamps)
    sec_day = (ts.dt.hour * 3600 + ts.dt.minute * 60 + ts.dt.second).to_numpy(float)
    sec_week = ts.dt.day_of_week.to_numpy(float) * SECONDS_PER_DAY + sec_day
    columns = [np.ones(len(ts))]
    for k in range(1, daily_order + 1):
        angle = 2 * np.pi * k * sec_day / SECONDS_PER_DAY
        columns += [np.sin(angle), np.cos(angle)]
    for k in range(1, weekly_order + 1):
        angle = 2 * np.pi * k * sec_week / SECONDS_PER_WEEK
        columns += [np.sin(angle), np.cos(angle)]
    return np.column_stack(columns)


class ArimaFourierForecaster:
    def __init__(
        self, order=(2, 0, 1), daily_order=4, weekly_order=3, context=672, maxiter=50
    ):
        self.order = tuple(order)
        self.daily_order = daily_order
        self.weekly_order = weekly_order
        self.context_rows = context  # lignes passées relues avant de prévoir
        self.maxiter = maxiter
        self.input_columns = [TIMESTAMP, TARGET_TIMESTAMP, CURRENT_USAGE]

    def _model(self, frame: pd.DataFrame) -> SARIMAX:
        exog = fourier_terms(frame[TIMESTAMP], self.daily_order, self.weekly_order)
        return SARIMAX(
            frame[CURRENT_USAGE].to_numpy(float), exog=exog, order=self.order, trend="n"
        )

    def fit(self, train: pd.DataFrame, y=None):
        check_regular(train)
        fitted = self._model(train).fit(disp=False, maxiter=self.maxiter)
        self.params_ = np.asarray(fitted.params, dtype=float)
        self.aic_ = float(fitted.aic)
        gap = pd.to_datetime(train[TARGET_TIMESTAMP]) - pd.to_datetime(train[TIMESTAMP])
        self.horizon_ = int(gap.iloc[0] / STEP)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Prévision à t + horizon pour chaque ligne t.

        Appeler ``forecast()`` de statsmodels à chaque t serait trop lent
        (des milliers d'appels). On fait le même calcul en une fois : le
        filtre de Kalman donne l'état du modèle à chaque t, puis la matrice
        de transition élevée à la puissance ``horizon`` projette cet état
        4 pas plus loin. Les termes de Fourier de l'instant cible sont ajoutés.
        """
        check_regular(frame)
        model = self._model(frame)
        states = model.filter(self.params_).filter_results.filtered_state
        design = model.ssm["design"].reshape(1, -1)
        transition = model.ssm["transition"].reshape(model.k_states, model.k_states)
        ahead = np.linalg.matrix_power(transition, self.horizon_)
        arma_part = (design @ ahead @ states).ravel()

        exog_target = fourier_terms(
            frame[TARGET_TIMESTAMP], self.daily_order, self.weekly_order
        )
        beta = self.params_[: exog_target.shape[1]]
        return exog_target @ beta + arma_part
