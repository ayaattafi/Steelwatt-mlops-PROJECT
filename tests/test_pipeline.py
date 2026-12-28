"""Test de bout en bout : featurize → split → train (MLflow) → evaluate.

Les 6 modèles (dont ARIMA-Fourier et LSTM) sont entraînés en version réduite.

Tout se passe dans un dossier temporaire avec une base MLflow dédiée et des
modèles réduits : le test ne touche ni aux données ni au registry du projet.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import pytest
import yaml
from mlflow.tracking import MlflowClient

from steelwatt.features.build import featurize_file
from steelwatt.features.split import split_file
from steelwatt.models.evaluate import evaluate_files
from steelwatt.models.pipelines import MODEL_NAMES
from steelwatt.models.train import CHAMPION_ALIAS, train_from_files
from tests.conftest import make_synthetic_df

PARAMS = {
    "features": {
        "horizon": 4,
        "lags": [1, 4, 96],
        "rolling_window": 4,
        "use_load_type": False,
    },
    "split": {"train_end": "2018-01-25", "val_end": "2018-02-05"},
    "train": {
        "random_state": 0,
        "experiment_name": "test-experiment",
        "registered_model_name": "test-model",
        "models": {
            "ridge": {"alpha": 1.0},
            "random_forest": {"n_estimators": 5, "max_depth": 4},
            "xgboost": {"n_estimators": 10, "max_depth": 3},
            "arima_fourier": {
                "order": [1, 0, 0],
                "daily_order": 2,
                "weekly_order": 1,
                "context": 96,
                "maxiter": 10,
            },
            "lstm": {"window": 16, "hidden_size": 4, "max_epochs": 2, "patience": 1},
        },
    },
}


def test_full_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Le pipeline complet produit le champion, le registry et les rapports."""
    monkeypatch.chdir(tmp_path)  # les artefacts MLflow restent dans tmp_path
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    params = tmp_path / "params.yaml"
    params.write_text(yaml.safe_dump(PARAMS), encoding="utf-8")
    raw = tmp_path / "raw.csv"
    make_synthetic_df(96 * 45).to_csv(raw, index=False)  # 45 jours

    featurize_file(raw, tmp_path / "features.parquet", params)
    parts = split_file(tmp_path / "features.parquet", tmp_path, params)
    assert all(len(part) > 0 for part in parts.values())

    report = train_from_files(
        tmp_path,
        tmp_path / "model.joblib",
        tmp_path / "train.json",
        params,
        tmp_path / "comparison.md",
        tmp_path / "figures",
    )
    assert set(report["models"]) == set(MODEL_NAMES)
    assert report["champion"] in report["models"]
    # Le champion est bien le meilleur en RMSE de validation.
    best = min(report["models"].values(), key=lambda m: m["val"]["rmse"])
    assert report["models"][report["champion"]] is best
    assert all({"val", "prod"} <= set(m) for m in report["models"].values())
    assert "(champion)" in (tmp_path / "comparison.md").read_text(encoding="utf-8")
    assert (tmp_path / "figures" / "lstm_loss.png").stat().st_size > 0
    assert (tmp_path / "model.joblib").exists()
    mlflow.set_tracking_uri(tracking_uri)
    version = MlflowClient().get_model_version_by_alias("test-model", CHAMPION_ALIAS)
    assert str(version.version) == report["registry_version"]

    metrics = evaluate_files(
        tmp_path,
        tmp_path / "model.joblib",
        tmp_path / "metrics.json",
        tmp_path / "plot.png",
    )
    assert set(metrics) == {"val", "prod"}
    assert json.loads((tmp_path / "metrics.json").read_text())["val"]["n_rows"] > 0
    assert (tmp_path / "plot.png").stat().st_size > 0
