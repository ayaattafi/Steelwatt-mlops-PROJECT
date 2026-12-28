"""Tests des modèles, des métriques et de la persistance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from steelwatt.models.baselines import PersistenceRegressor
from steelwatt.models.metrics import gain_vs_baseline, mape, regression_metrics
from steelwatt.models.pipelines import TABULAR_MODEL_NAMES, build_model

NUMERIC, CATEGORICAL = ["Usage_kWh", "lag_1"], ["WeekStatus"]
SMALL_HYPERPARAMS = {
    "persistence": {},
    "ridge": {"alpha": 1.0},
    "random_forest": {"n_estimators": 5, "max_depth": 3},
    "xgboost": {"n_estimators": 5, "max_depth": 2},
}


@pytest.fixture
def data() -> tuple[pd.DataFrame, pd.Series]:
    """Fixture : petit jeu de données de régression.

    Returns:
        Les features et la cible.
    """
    rng = np.random.default_rng(0)
    x = pd.DataFrame(
        {
            "Usage_kWh": rng.uniform(0, 100, 60),
            "lag_1": rng.uniform(0, 100, 60),
            "WeekStatus": rng.choice(["Weekday", "Weekend"], 60),
        }
    )
    return x, x["Usage_kWh"] * 0.5 + 3


def test_persistence_predicts_current_usage(data: tuple) -> None:
    """La persistance renvoie la consommation actuelle."""
    x, y = data
    pred = PersistenceRegressor().fit(x, y).predict(x)
    np.testing.assert_array_equal(pred, x["Usage_kWh"].to_numpy())


def test_persistence_requires_usage_column(data: tuple) -> None:
    """Sans colonne de consommation, la persistance refuse de s'entraîner."""
    x, y = data
    with pytest.raises(KeyError):
        PersistenceRegressor().fit(x.drop(columns="Usage_kWh"), y)


@pytest.mark.parametrize("name", TABULAR_MODEL_NAMES)
def test_every_tabular_model_fits_and_predicts(data: tuple, name: str) -> None:
    """Chaque modèle tabulaire s'entraîne et prédit une valeur par ligne."""
    x, y = data
    model = build_model(name, NUMERIC, CATEGORICAL, SMALL_HYPERPARAMS[name], 0)
    pred = model.fit(x, y).predict(x)
    assert pred.shape == (len(x),)
    assert np.isfinite(pred).all()


def test_unknown_model_is_rejected() -> None:
    """Un nom de modèle inconnu lève une erreur explicite."""
    with pytest.raises(ValueError, match="inconnu"):
        build_model("inexistant", NUMERIC, CATEGORICAL, {}, 0)


def test_regression_metrics_on_known_values() -> None:
    """MAE, RMSE, R² et MAPE correspondent aux valeurs calculées à la main."""
    metrics = regression_metrics(np.array([0.0, 2.0, 4.0]), np.array([1.0, 2.0, 3.0]))
    assert metrics["mae"] == pytest.approx(2 / 3)
    assert metrics["rmse"] == pytest.approx(np.sqrt(2 / 3))
    assert metrics["r2"] == pytest.approx(1 - 2 / 8)
    assert np.isnan(metrics["mape"])  # aucune valeur au-dessus de 5 kWh


def test_mape_ignores_small_values() -> None:
    """La MAPE ne compte que les intervalles au-dessus du seuil."""
    y_true = np.array([1.0, 10.0, 20.0])
    y_pred = np.array([100.0, 11.0, 18.0])  # la 1re erreur, sous 5 kWh, est ignorée
    assert mape(y_true, y_pred, min_value=5.0) == pytest.approx(100 * (0.1 + 0.1) / 2)


def test_gain_vs_baseline() -> None:
    """Une MAE divisée par deux correspond à un gain de 50 %."""
    assert gain_vs_baseline(5.0, 10.0) == pytest.approx(0.5)
