"""Enregistrement MLflow des modèles qui ne sont pas des pipelines scikit-learn.

Le modèle entraîné est sauvegardé avec joblib comme artefact ; ``ForecasterModel``
explique à MLflow comment le recharger. Toutes les versions du registry se
chargent alors de la même façon avec ``mlflow.pyfunc.load_model``.
"""

import tempfile
from importlib.metadata import version
from pathlib import Path

import joblib
import mlflow

REQUIREMENTS = ["mlflow", "numpy", "pandas", "scikit-learn", "statsmodels", "torch"]


class ForecasterModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.forecaster = joblib.load(context.artifacts["forecaster"])

    def predict(self, context, model_input, params=None):
        return self.forecaster.predict(model_input)


def log_forecaster(forecaster, signature):
    """Journalise le modèle dans le run MLflow actif et renvoie ses informations."""
    # « 2.16.0+cpu » -> « 2.16.0 » : le suffixe local n'existe pas sur PyPI.
    requirements = [f"{pkg}=={version(pkg).split('+')[0]}" for pkg in REQUIREMENTS]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "forecaster.joblib"
        joblib.dump(forecaster, path)
        return mlflow.pyfunc.log_model(
            name="model",
            python_model=ForecasterModel(),
            artifacts={"forecaster": str(path)},
            signature=signature,
            pip_requirements=requirements,
        )
