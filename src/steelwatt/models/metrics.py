"""Métriques de régression communes à tous les modèles."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MAPE_MIN_KWH = 5.0


def mape(y_true, y_pred, min_value=MAPE_MIN_KWH) -> float:
    """MAPE calculée seulement là où la consommation dépasse ``min_value`` kWh."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = y_true > min_value
    if not mask.any():
        return float("nan")
    return float(100 * np.mean(np.abs(y_true[mask] - y_pred[mask]) / y_true[mask]))


def regression_metrics(y_true, y_pred, mape_min=MAPE_MIN_KWH) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": mape(y_true, y_pred, mape_min),
    }


def gain_vs_baseline(mae: float, baseline_mae: float) -> float:
    """Réduction relative de la MAE par rapport à la référence (0.25 = 25 %)."""
    return float(1.0 - mae / baseline_mae)
