"""Tests du découpage temporel."""

from __future__ import annotations

import pandas as pd
import pytest

from steelwatt.features.build import TARGET_TIMESTAMP
from steelwatt.features.split import split_by_time


@pytest.fixture
def features() -> pd.DataFrame:
    """Fixture : une ligne par jour de janvier à décembre 2018.

    Returns:
        Une table minimale avec l'horodatage de la cible.
    """
    stamps = pd.date_range("2018-01-01", "2018-12-31", freq="D")
    return pd.DataFrame({TARGET_TIMESTAMP: stamps, "x": range(len(stamps))})


def test_split_periods_are_disjoint_and_ordered(features: pd.DataFrame) -> None:
    """Chaque période suit la précédente, sans chevauchement ni ligne perdue."""
    parts = split_by_time(features, "2018-09-01", "2018-11-01")
    train, val, prod = parts["train"], parts["val"], parts["prod"]
    assert len(train) + len(val) + len(prod) == len(features)
    assert train[TARGET_TIMESTAMP].max() < val[TARGET_TIMESTAMP].min()
    assert val[TARGET_TIMESTAMP].max() < prod[TARGET_TIMESTAMP].min()
    assert train[TARGET_TIMESTAMP].max() == pd.Timestamp("2018-08-31")
    assert val[TARGET_TIMESTAMP].min() == pd.Timestamp("2018-09-01")
    assert prod[TARGET_TIMESTAMP].min() == pd.Timestamp("2018-11-01")


def test_split_rejects_inverted_dates(features: pd.DataFrame) -> None:
    """La fin de l'entraînement doit précéder le début de la production."""
    with pytest.raises(ValueError, match="antérieure"):
        split_by_time(features, "2018-11-01", "2018-09-01")
