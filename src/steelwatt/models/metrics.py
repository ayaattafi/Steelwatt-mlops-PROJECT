"""Métriques de régression utilisées pour comparer les modèles."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcule MAE, RMSE et R².

    Args:
        y_true: Valeurs observées.
        y_pred: Valeurs prévues.

    Returns:
        Les métriques ``mae``, ``rmse`` et ``r2``.
    """
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def gain_vs_baseline(mae: float, baseline_mae: float) -> float:
    """Calcule le gain relatif de MAE par rapport à une référence.

    Args:
        mae: MAE du modèle.
        baseline_mae: MAE de la référence (persistance).

    Returns:
        Le gain, par exemple ``0.25`` pour une MAE réduite de 25 %.
    """
    return float(1.0 - mae / baseline_mae)
