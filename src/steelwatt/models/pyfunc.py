"""Enregistrement MLflow des modèles de séries temporelles (format ``pyfunc``).

Le format scikit-learn de MLflow (sérialisé avec skops) ne sait pas décrire un
réseau PyTorch ni un modèle statsmodels. On utilise donc le format générique
``pyfunc`` : le modèle entraîné est sauvegardé avec joblib comme artefact, et
une petite classe explique à MLflow comment le recharger et prédire. Toute
version du registry, quel que soit son type, se charge alors de la même façon
avec ``mlflow.pyfunc.load_model``.
"""

from __future__ import annotations

import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.models.model import ModelInfo

REQUIREMENTS: tuple[str, ...] = (
    "mlflow",
    "numpy",
    "pandas",
    "scikit-learn",
    "statsmodels",
    "torch",
)


class ForecasterModel(mlflow.pyfunc.PythonModel):
    """Enveloppe MLflow d'un prévisionniste sauvegardé avec joblib."""

    def load_context(self, context: Any) -> None:
        """Recharge le prévisionniste depuis les artefacts du modèle MLflow.

        Args:
            context: Contexte MLflow contenant le chemin de l'artefact.
        """
        self.forecaster = joblib.load(context.artifacts["forecaster"])

    def predict(
        self, context: Any, model_input: pd.DataFrame, params: Any = None
    ) -> np.ndarray:
        """Prévoit chaque ligne (contexte passé inclus en tête de ``model_input``).

        Args:
            context: Contexte MLflow (non utilisé).
            model_input: Lignes consécutives à prévoir.
            params: Paramètres d'inférence (non utilisés).

        Returns:
            Une prévision par ligne.
        """
        return self.forecaster.predict(model_input)


def log_forecaster(forecaster: Any, signature: ModelSignature) -> ModelInfo:
    """Journalise un prévisionniste dans le run MLflow actif.

    Args:
        forecaster: Modèle entraîné (``LSTMForecaster`` ou ARIMA).
        signature: Schéma d'entrée / sortie du modèle.

    Returns:
        Les informations du modèle journalisé (dont son URI).
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "forecaster.joblib"
        joblib.dump(forecaster, path)
        return mlflow.pyfunc.log_model(
            name="model",
            python_model=ForecasterModel(),
            artifacts={"forecaster": str(path)},
            signature=signature,
            # « 2.16.0+cpu » -> « 2.16.0 » : le suffixe local n'existe pas sur PyPI.
            pip_requirements=[
                f"{pkg}=={version(pkg).split('+')[0]}" for pkg in REQUIREMENTS
            ],
        )
