"""Métriques de régression utilisées pour comparer les modèles."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DEFAULT_MAPE_MIN: float = 5.0


def mape(
    y_true: np.ndarray, y_pred: np.ndarray, min_value: float = DEFAULT_MAPE_MIN
) -> float:
    """Erreur absolue moyenne en pourcentage, sur les valeurs significatives.

    La moitié des intervalles consomme moins de 5 kWh (usine à l'arrêt) :
    diviser par une valeur proche de 0 ferait exploser le pourcentage. La MAPE
    n'est donc calculée que là où la consommation réelle dépasse ``min_value``.

    Args:
        y_true: Valeurs observées.
        y_pred: Valeurs prévues.
        min_value: Seuil (kWh) en dessous duquel un intervalle est ignoré.

    Returns:
        La MAPE en pourcentage, ou ``NaN`` si aucune valeur ne dépasse le seuil.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = y_true > min_value
    if not mask.any():
        return float("nan")
    return float(100 * np.mean(np.abs(y_true[mask] - y_pred[mask]) / y_true[mask]))


def regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, mape_min: float = DEFAULT_MAPE_MIN
) -> dict[str, float]:
    """Calcule MAE, RMSE, R² et MAPE.

    Args:
        y_true: Valeurs observées.
        y_pred: Valeurs prévues.
        mape_min: Seuil (kWh) de la MAPE.

    Returns:
        Les métriques ``mae``, ``rmse``, ``r2`` et ``mape`` (en %).
    """
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": mape(y_true, y_pred, mape_min),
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
