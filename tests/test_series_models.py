"""Tests des modèles de séries temporelles (ARIMA-Fourier, LSTM) et du contexte."""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.models import infer_signature
from statsmodels.tsa.statespace.sarimax import SARIMAX

from steelwatt.features.build import CURRENT_USAGE, TARGET, TIMESTAMP, build_features
from steelwatt.models.context import check_regular, predict_split
from steelwatt.models.pyfunc import log_forecaster
from steelwatt.models.sequence import (
    LSTMForecaster,
    plot_loss_curve,
    sequence_inputs,
)
from steelwatt.models.statistical import ArimaFourierForecaster, fourier_terms
from tests.conftest import make_synthetic_df

SMALL_ARIMA = {
    "order": [1, 0, 0],
    "daily_order": 2,
    "weekly_order": 1,
    "context": 96,
    "maxiter": 20,
}
SMALL_LSTM = {
    "window": 16,
    "hidden_size": 4,
    "max_epochs": 3,
    "batch_size": 64,
    "patience": 1,
    "random_state": 0,
}


@pytest.fixture(scope="module")
def frames() -> pd.DataFrame:
    """Fixture : 12 jours de features avec une consommation journalière bruitée.

    Returns:
        La table de features (une ligne par instant de prévision).
    """
    raw = make_synthetic_df(96 * 12)
    rng = np.random.default_rng(0)
    phase = 2 * np.pi * raw["NSM"] / 86_400
    raw["Usage_kWh"] = 40 + 30 * np.sin(phase) + rng.normal(0, 3, len(raw))
    return build_features(raw, 4, [1, 4, 96], 4, False)


def _split(frame: pd.DataFrame, n_train: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coupe la table en deux périodes consécutives."""
    return frame.iloc[:n_train].reset_index(drop=True), frame.iloc[
        n_train:
    ].reset_index(drop=True)


def test_fourier_terms_follow_the_calendar() -> None:
    """Les termes de Fourier valent la même chose à 24 h et 7 jours d'écart."""
    ts = pd.Series(pd.date_range("2018-01-01", periods=96 * 8, freq="15min"))
    terms = fourier_terms(ts, daily_order=2, weekly_order=1)
    assert terms.shape == (len(ts), 1 + 2 * 3)
    np.testing.assert_allclose(terms[0, :5], terms[96, :5], atol=1e-9)
    np.testing.assert_allclose(terms[0], terms[96 * 7], atol=1e-9)


def test_check_regular_rejects_gaps(frames: pd.DataFrame) -> None:
    """Un trou dans la série est refusé plutôt que prévu en silence."""
    check_regular(frames)
    with pytest.raises(ValueError, match="pas régulier"):
        check_regular(frames.drop(index=10))


def test_arima_matches_statsmodels_forecast(frames: pd.DataFrame) -> None:
    """La prévision vectorisée à 4 pas égale celle de statsmodels."""
    train, _ = _split(frames, 96 * 7)
    model = ArimaFourierForecaster(**SMALL_ARIMA).fit(train)
    pred = model.predict(train)
    origin = 300
    sub = train.iloc[: origin + 1]
    result = SARIMAX(
        sub[CURRENT_USAGE].to_numpy(float),
        exog=fourier_terms(sub[TIMESTAMP], 2, 1),
        order=(1, 0, 0),
        trend="n",
    ).filter(model.params_)
    future = pd.Series(
        pd.date_range(
            sub[TIMESTAMP].iloc[-1] + pd.Timedelta(minutes=15), periods=4, freq="15min"
        )
    )
    expected = result.forecast(steps=4, exog=fourier_terms(future, 2, 1))[-1]
    assert pred[origin] == pytest.approx(expected)
    assert model.horizon_ == 4


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ArimaFourierForecaster(**SMALL_ARIMA),
        lambda: LSTMForecaster(**SMALL_LSTM),
    ],
    ids=["arima_fourier", "lstm"],
)
def test_series_models_do_not_look_ahead(frames: pd.DataFrame, factory) -> None:
    """Modifier le futur ne change aucune prévision faite avant lui."""
    train, test = _split(frames, 96 * 8)
    model = factory().fit(train)
    pred = predict_split(model, test, train)
    assert pred.shape == (len(test),)
    assert np.isfinite(pred).all()

    cut = 100
    altered = test.copy()
    altered.loc[cut + 1 :, CURRENT_USAGE] += 500.0
    altered.loc[cut + 1 :, TARGET] += 500.0
    pred_altered = predict_split(model, altered, train)
    np.testing.assert_allclose(pred[: cut + 1], pred_altered[: cut + 1])
    assert not np.allclose(pred[cut + 1 :], pred_altered[cut + 1 :])


def test_lstm_scaler_fitted_on_train_part_only(frames: pd.DataFrame) -> None:
    """La normalisation n'utilise que la partie d'apprentissage du train."""
    train, _ = _split(frames, 96 * 8)
    model = LSTMForecaster(**SMALL_LSTM).fit(train)
    n_fit = int(len(train) * 0.9)
    expected = sequence_inputs(train)[:n_fit].mean(axis=0)
    np.testing.assert_allclose(model.x_scaler_.mean_, expected, rtol=1e-5)
    assert 1 <= model.best_epoch_ <= len(model.history_) <= SMALL_LSTM["max_epochs"]
    assert plot_loss_curve(model.history_, model.best_epoch_).axes


def test_lstm_needs_full_window(frames: pd.DataFrame) -> None:
    """Sans 24 h d'historique, le LSTM ne prévoit pas (NaN) au lieu d'inventer."""
    train, _ = _split(frames, 96 * 8)
    model = LSTMForecaster(**SMALL_LSTM).fit(train)
    pred = model.predict(train)
    assert np.isnan(pred[: SMALL_LSTM["window"] - 1]).all()
    assert np.isfinite(pred[SMALL_LSTM["window"] - 1 :]).all()
    assert np.isnan(model.predict(train.head(5))).all()
    assert model.requires_context == SMALL_LSTM["window"] - 1


def test_lstm_rejects_too_short_train(frames: pd.DataFrame) -> None:
    """Un train plus court que la fenêtre lève une erreur claire."""
    with pytest.raises(ValueError, match="trop court"):
        LSTMForecaster(**SMALL_LSTM).fit(frames.head(10))


def test_forecaster_round_trip_through_mlflow(
    frames: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Un modèle enregistré en pyfunc se recharge et prédit la même chose."""
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("round-trip-test")  # pas d'état hérité d'un autre test
    train, test = _split(frames, 96 * 8)
    model = ArimaFourierForecaster(**SMALL_ARIMA).fit(train)
    sample = test[model.input_columns].head(50)
    expected = model.predict(sample)
    with mlflow.start_run():
        info = log_forecaster(model, infer_signature(sample, expected))
    loaded = mlflow.pyfunc.load_model(info.model_uri)
    np.testing.assert_allclose(np.asarray(loaded.predict(sample)), expected)
