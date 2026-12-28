"""Construction des 6 modèles comparés."""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from steelwatt.models.baselines import Persistence
from steelwatt.models.sequence import LSTMForecaster
from steelwatt.models.statistical import ArimaFourierForecaster

TABULAR_MODEL_NAMES = ["persistence", "ridge", "random_forest", "xgboost"]
SEQUENCE_MODEL_NAMES = ["arima_fourier", "lstm"]
MODEL_NAMES = TABULAR_MODEL_NAMES + SEQUENCE_MODEL_NAMES


def tabular_pipeline(
    regressor, numeric: list, categorical: list, scale: bool
) -> Pipeline:
    """One-hot des catégories (+ standardisation si ``scale``) puis régresseur."""
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler() if scale else "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", regressor)])


def build_model(
    name: str, numeric: list, categorical: list, hyperparams: dict, random_state: int
):
    if name == "persistence":
        return Persistence()
    if name == "ridge":
        return tabular_pipeline(Ridge(**hyperparams), numeric, categorical, scale=True)
    if name == "random_forest":
        forest = RandomForestRegressor(
            **hyperparams, random_state=random_state, n_jobs=-1
        )
        return tabular_pipeline(forest, numeric, categorical, scale=False)
    if name == "xgboost":
        xgb = XGBRegressor(**hyperparams, random_state=random_state, n_jobs=-1)
        return tabular_pipeline(xgb, numeric, categorical, scale=False)
    if name == "arima_fourier":
        return ArimaFourierForecaster(**hyperparams)
    if name == "lstm":
        return LSTMForecaster(**hyperparams, random_state=random_state)
    raise ValueError(f"Modèle inconnu : {name}")
