"""Prévision commune aux deux familles de modèles.

Les modèles tabulaires (Ridge, forêt, XGBoost) prévoient une ligne à partir de
ses seules features. Les modèles de séquence (LSTM, ARIMA) lisent aussi les
``context_rows`` lignes précédentes : pour prévoir le début d'une période, on
leur passe la fin de la période d'avant (uniquement du passé).
"""

import numpy as np
import pandas as pd

from steelwatt.models.sequence import LSTMForecaster
from steelwatt.models.statistical import ArimaFourierForecaster

SEQUENCE_MODELS = (LSTMForecaster, ArimaFourierForecaster)


def context_rows(model) -> int:
    """Lignes passées dont le modèle a besoin avant sa première prévision."""
    if isinstance(model, SEQUENCE_MODELS):
        return model.context_rows
    return 0


def predict_with_history(
    model, data: pd.DataFrame, history: pd.DataFrame = None
) -> np.ndarray:
    """Une prévision par ligne de ``data`` ; ``history`` la précède dans le temps."""
    n_context = context_rows(model)
    if n_context == 0 or history is None or len(history) == 0:
        return np.asarray(model.predict(data), dtype=float)
    frame = pd.concat([history.tail(n_context), data], ignore_index=True)
    pred = np.asarray(model.predict(frame), dtype=float)
    return pred[len(frame) - len(data) :]
