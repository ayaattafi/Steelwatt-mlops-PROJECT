"""Construction des modèles comparés.

* Modèles tabulaires (pipelines scikit-learn) : une ligne de features suffit.
* Modèles de séries temporelles (ARIMA-Fourier, LSTM) : ils lisent eux-mêmes
  la suite des observations passées (voir ``steelwatt.models.context``).
"""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from steelwatt.models.baselines import PersistenceRegressor
from steelwatt.models.sequence import LSTMForecaster
from steelwatt.models.statistical import ArimaFourierForecaster

TABULAR_MODEL_NAMES: tuple[str, ...] = (
    "persistence",
    "ridge",
    "random_forest",
    "xgboost",
)
SEQUENCE_MODEL_NAMES: tuple[str, ...] = ("arima_fourier", "lstm")
MODEL_NAMES: tuple[str, ...] = TABULAR_MODEL_NAMES + SEQUENCE_MODEL_NAMES


def _preprocessor(
    numeric: list[str], categorical: list[str], scale: bool
) -> ColumnTransformer:
    """Prépare l'encodage des features.

    Args:
        numeric: Features numériques.
        categorical: Features catégorielles (encodées en one-hot).
        scale: Standardiser les numériques (utile pour Ridge).

    Returns:
        Le transformateur de colonnes.
    """
    return ColumnTransformer(
        [
            ("num", StandardScaler() if scale else "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


def build_model(
    name: str,
    numeric: list[str],
    categorical: list[str],
    hyperparams: dict[str, Any],
    random_state: int,
) -> Any:
    """Construit un modèle non entraîné.

    Args:
        name: Nom du modèle, parmi ``MODEL_NAMES``.
        numeric: Features numériques.
        categorical: Features catégorielles.
        hyperparams: Hyperparamètres du modèle (vide pour la persistance).
        random_state: Graine aléatoire.

    Returns:
        Un pipeline scikit-learn (modèles tabulaires) ou un prévisionniste de
        séries temporelles, qui s'entraîne sur les lignes complètes du train.

    Raises:
        ValueError: Si le nom de modèle est inconnu.
    """
    if name == "arima_fourier":
        return ArimaFourierForecaster(**hyperparams)
    if name == "lstm":
        return LSTMForecaster(**hyperparams, random_state=random_state)
    if name == "persistence":
        return Pipeline([("model", PersistenceRegressor())])
    if name == "ridge":
        regressor: Any = Ridge(**hyperparams)
        scale = True
    elif name == "random_forest":
        regressor = RandomForestRegressor(
            **hyperparams, random_state=random_state, n_jobs=-1
        )
        scale = False
    elif name == "xgboost":
        regressor = XGBRegressor(**hyperparams, random_state=random_state, n_jobs=-1)
        scale = False
    else:
        raise ValueError(f"Modèle inconnu : {name}")
    return Pipeline(
        [
            ("preprocess", _preprocessor(numeric, categorical, scale)),
            ("model", regressor),
        ]
    )
