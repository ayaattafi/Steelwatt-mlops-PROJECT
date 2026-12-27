"""Tests de la construction des features : exactitude et absence de fuite."""

from __future__ import annotations

import pandas as pd
import pytest

from steelwatt.features.build import (
    TARGET,
    TARGET_TIMESTAMP,
    TIMESTAMP,
    build_features,
    get_feature_columns,
)
from tests.conftest import make_synthetic_df

HORIZON, LAGS, WINDOW = 4, [1, 4, 96], 4


def _build(raw: pd.DataFrame, use_load_type: bool = False) -> pd.DataFrame:
    """Construit les features avec les paramètres du projet.

    Args:
        raw: Dataset brut synthétique.
        use_load_type: Inclure ``Load_Type``.

    Returns:
        La table de features.
    """
    return build_features(raw, HORIZON, LAGS, WINDOW, use_load_type)


@pytest.fixture
def raw() -> pd.DataFrame:
    """Fixture : deux jours et demi de données synthétiques (240 intervalles).

    Returns:
        Le dataset brut synthétique.
    """
    return make_synthetic_df(240)


def test_target_is_usage_one_hour_later(raw: pd.DataFrame) -> None:
    """La cible est la consommation 4 pas (1 h) après l'instant de prévision."""
    feats = _build(raw)
    usage = raw["Usage_kWh"]
    first = feats.iloc[0]
    row = int(LAGS[-1])  # première ligne complète : il faut 96 pas d'historique
    assert first["Usage_kWh"] == usage[row]
    assert first[TARGET] == usage[row + HORIZON]
    assert first[TARGET_TIMESTAMP] - first[TIMESTAMP] == pd.Timedelta(hours=1)


def test_lags_and_rolling_mean_use_only_the_past(raw: pd.DataFrame) -> None:
    """Retards et moyenne glissante portent sur l'intervalle courant et le passé."""
    feats = _build(raw)
    usage, row = raw["Usage_kWh"], int(LAGS[-1])
    first = feats.iloc[0]
    for lag in LAGS:
        assert first[f"lag_{lag}"] == usage[row - lag]
    assert first[f"rolling_mean_{WINDOW}"] == pytest.approx(
        usage[row - WINDOW + 1 : row + 1].mean()
    )


def test_no_future_information_in_features(raw: pd.DataFrame) -> None:
    """Modifier les données après t ne change aucune feature calculée à t."""
    before = _build(raw)
    altered = raw.copy()
    cut = 150
    altered.loc[cut + 1 :, "Usage_kWh"] = 999.0
    altered.loc[cut + 1 :, "Lagging_Current_Power_Factor"] = 1.0
    after = _build(altered)

    numeric, categorical = get_feature_columns(LAGS, WINDOW, False)
    cut_stamp = pd.Timestamp("2018-01-01 00:15") + cut * pd.Timedelta(minutes=15)
    known = before[TIMESTAMP] <= cut_stamp
    assert known.sum() > 0
    pd.testing.assert_frame_equal(
        before.loc[known, numeric + categorical],
        after.loc[known, numeric + categorical],
    )
    # La cible, elle, voit bien le futur modifié : c'est ce qu'on prévoit.
    assert not before.loc[known, TARGET].equals(after.loc[known, TARGET])


def test_rows_with_missing_history_or_target_are_dropped(raw: pd.DataFrame) -> None:
    """Les 96 premières lignes (historique) et les 4 dernières (cible) sont retirées."""
    feats = _build(raw)
    assert len(feats) == len(raw) - LAGS[-1] - HORIZON
    assert not feats.isna().any().any()


def test_nsm_target_wraps_around_midnight(raw: pd.DataFrame) -> None:
    """L'heure de la cible repasse à 0 après minuit."""
    feats = _build(raw)
    expected = (feats["NSM"] + 3600) % 86_400
    assert (feats["NSM_target"] == expected).all()


def test_load_type_is_optional(raw: pd.DataFrame) -> None:
    """Load_Type n'est inclus que sur demande."""
    assert "Load_Type" not in _build(raw).columns
    assert "Load_Type" in _build(raw, use_load_type=True).columns


def test_irregular_series_is_rejected(raw: pd.DataFrame) -> None:
    """Un trou dans la série empêche de calculer des retards fiables."""
    with pytest.raises(ValueError, match="pas régulier"):
        _build(raw.drop(index=50))
