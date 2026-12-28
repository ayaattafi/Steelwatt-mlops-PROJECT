"""Tests de l'API FastAPI : routes, validation Pydantic et cohérence des prévisions."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from steelwatt.api.main import create_app
from steelwatt.api.service import ModelService
from steelwatt.data.validate import parse_timestamps
from steelwatt.features.build import TARGET, build_features, calendar_columns
from steelwatt.models.pipelines import build_model
from steelwatt.models.sequence import LSTMForecaster
from tests.conftest import make_synthetic_df

FEATURES = {
    "horizon": 4,
    "lags": [1, 4, 96],
    "rolling_window": 4,
    "use_load_type": False,
}
REPORT = {
    "champion": "ridge",
    "selection_metric": "val_rmse",
    "registry_version": "7",
    "models": {"ridge": {"val": {"rmse": 1.5, "mae": 1.0, "mape": float("nan")}}},
}


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    """Fixture : 6 jours bruts avec une consommation journalière bruitée."""
    df = make_synthetic_df(96 * 6)
    rng = np.random.default_rng(1)
    df["Usage_kWh"] = 40 + 30 * np.sin(2 * np.pi * df["NSM"] / 86_400)
    df["Usage_kWh"] += rng.uniform(0, 3, len(df))
    df["ts"] = parse_timestamps(df["date"])
    calendar = calendar_columns(df["ts"])  # vrais jours de la semaine
    df["WeekStatus"], df["Day_of_week"] = (
        calendar["WeekStatus"],
        calendar["Day_of_week"],
    )
    return df


@pytest.fixture(scope="module")
def features(raw: pd.DataFrame) -> pd.DataFrame:
    """Fixture : table de features construite par le pipeline d'entraînement."""
    return build_features(raw.drop(columns="ts"), **FEATURES)


@pytest.fixture(scope="module")
def service(features: pd.DataFrame) -> ModelService:
    """Fixture : service avec un Ridge entraîné sur les features synthétiques."""
    svc = ModelService(None, FEATURES, REPORT)
    model = build_model("ridge", *_split_columns(svc), {"alpha": 1.0}, 0)
    svc.model = model.fit(features[svc.features], features[TARGET])
    return svc


def _split_columns(svc: ModelService) -> tuple[list[str], list[str]]:
    """Sépare les features numériques et catégorielles du service."""
    categorical = ["WeekStatus", "Day_of_week"]
    return [f for f in svc.features if f not in categorical], categorical


def _observations(raw: pd.DataFrame, end: int, n: int) -> list:
    """Construit ``n`` observations JSON se terminant à la ligne ``end``."""
    rows = raw.iloc[end - n + 1 : end + 1]
    return [
        {
            "timestamp": r["ts"].isoformat(),
            "usage_kwh": r["Usage_kWh"],
            "lagging_reactive_power_kvarh": r["Lagging_Current_Reactive.Power_kVarh"],
            "leading_reactive_power_kvarh": r["Leading_Current_Reactive_Power_kVarh"],
            "lagging_power_factor": r["Lagging_Current_Power_Factor"],
            "leading_power_factor": r["Leading_Current_Power_Factor"],
        }
        for _, r in rows.iterrows()
    ]


@pytest.fixture
def client(service: ModelService) -> TestClient:
    """Fixture : client HTTP de test sur l'application."""
    with TestClient(create_app(service)) as test_client:
        yield test_client


def test_health_ok(client: TestClient) -> None:
    """Avec un modèle chargé, /health répond 200."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_health_without_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Sans modèle, le serveur démarre mais /health et /predict répondent 503."""
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "absent.joblib"))
    monkeypatch.setenv("TRAIN_REPORT_PATH", str(tmp_path / "absent.json"))
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 503
        assert client.get("/model-info").status_code == 503


def test_model_info(client: TestClient) -> None:
    """/model-info décrit le modèle, sa version et le nombre d'observations requis."""
    info = client.get("/model-info").json()
    assert info["model_name"] == "ridge"
    assert info["model_version"] == "7"
    assert info["model_type"] == "tabular"
    assert info["horizon_minutes"] == 60
    assert info["required_observations"] == 97
    assert info["validation_metrics"] == {"rmse": 1.5, "mae": 1.0}  # NaN retiré


def test_predict_matches_training_pipeline(
    client: TestClient, raw: pd.DataFrame, features: pd.DataFrame, service: ModelService
) -> None:
    """L'API calcule les mêmes features et la même prévision qu'à l'entraînement."""
    end = 300
    response = client.post(
        "/predict", json={"observations": _observations(raw, end, 97)}
    )
    assert response.status_code == 200
    body = response.json()
    stamp = raw["ts"].iloc[end]
    row = features[features["timestamp"] == stamp]
    expected = max(float(service.model.predict(row)[0]), 0.0)
    assert body["prediction_kwh"] == pytest.approx(expected)
    assert pd.Timestamp(body["target_timestamp"]) == stamp + pd.Timedelta(hours=1)
    assert body["model_name"] == "ridge"


def test_predict_rejects_too_short_sequence(
    client: TestClient, raw: pd.DataFrame
) -> None:
    """Moins de 97 observations : refus explicite en 422."""
    response = client.post(
        "/predict", json={"observations": _observations(raw, 300, 96)}
    )
    assert response.status_code == 422
    assert "au moins 97" in response.json()["detail"]


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda obs: obs.pop(10),  # trou dans la séquence
        lambda obs: obs.reverse(),  # désordre
        lambda obs: obs[0].update(usage_kwh=-1.0),  # consommation négative
        lambda obs: obs[0].update(lagging_power_factor=150.0),  # > 100 %
        lambda obs: obs[0].update(inconnu=1),  # champ inattendu
        lambda obs: obs[0].pop("usage_kwh"),  # champ manquant
    ],
    ids=["gap", "order", "negative", "power_factor", "extra", "missing"],
)
def test_predict_rejects_invalid_input(
    client: TestClient, raw: pd.DataFrame, corrupt
) -> None:
    """Pydantic refuse toute observation ou séquence invalide (422)."""
    observations = _observations(raw, 300, 98)
    corrupt(observations)
    assert (
        client.post("/predict", json={"observations": observations}).status_code == 422
    )


def test_metrics_count_predictions(client: TestClient, raw: pd.DataFrame) -> None:
    """/metrics expose les compteurs Prometheus mis à jour par /predict."""
    client.post("/predict", json={"observations": _observations(raw, 300, 97)})
    text = client.get("/metrics").text
    assert 'steelwatt_predictions_total{model="ridge",version="7"}' in text
    assert "steelwatt_prediction_latency_seconds_count" in text
    assert "steelwatt_model_loaded 1.0" in text


def test_negative_prediction_is_clipped(raw: pd.DataFrame) -> None:
    """Une prévision négative est ramenée à 0 kWh."""

    class Negative:
        """Modèle factice qui prévoit toujours -5 kWh."""

        def predict(self, frame: pd.DataFrame) -> np.ndarray:
            return np.full(len(frame), -5.0)

    svc = ModelService(Negative(), FEATURES, REPORT)
    assert svc.predict(_observations(raw, 300, 97)).value == 0.0


def test_lstm_service_needs_window_context(
    raw: pd.DataFrame, features: pd.DataFrame
) -> None:
    """Un LSTM servi demande 96 pas de lags + sa fenêtre, et prévoit."""
    lstm = LSTMForecaster(window=16, hidden_size=4, max_epochs=1, random_state=0)
    svc = ModelService(lstm.fit(features), FEATURES, {"champion": "lstm"})
    assert svc.model_type == "series"
    assert svc.required_observations == 97 + 15
    result = svc.predict(_observations(raw, 400, svc.required_observations))
    assert np.isfinite(result.value)


def test_calendar_columns_follow_dataset_convention() -> None:
    """Minuit appartient à la journée qui se termine (convention du dataset)."""
    stamps = pd.Series(
        pd.to_datetime(
            [
                "2018-01-01 00:15",  # lundi
                "2018-01-02 00:00",  # fin du lundi
                "2018-01-06 12:00",  # samedi
                "2018-01-08 00:00",  # fin du dimanche
            ]
        )
    )
    calendar = calendar_columns(stamps)
    assert calendar["NSM"].tolist() == [900, 0, 43_200, 0]
    assert calendar["Day_of_week"].tolist() == [
        "Monday",
        "Monday",
        "Saturday",
        "Sunday",
    ]
    assert calendar["WeekStatus"].tolist() == [
        "Weekday",
        "Weekday",
        "Weekend",
        "Weekend",
    ]


def test_predict_batch_matches_single_predictions(
    client: TestClient, raw: pd.DataFrame, features: pd.DataFrame, service: ModelService
) -> None:
    """Chaque prévision du lot égale /predict sur la même fenêtre et le pipeline."""
    end, n = 400, 120
    response = client.post(
        "/predict/batch", json={"observations": _observations(raw, end, n)}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["n_predictions"] == n - 97 + 1 == len(body["predictions"])
    stamps = [pd.Timestamp(p["timestamp"]) for p in body["predictions"]]
    assert stamps == list(raw["ts"].iloc[end - len(stamps) + 1 : end + 1])
    for offset in (0, 11, len(stamps) - 1):  # premier, milieu, dernier
        point = body["predictions"][offset]
        row_end = end - len(stamps) + 1 + offset
        single = client.post(
            "/predict", json={"observations": _observations(raw, row_end, 97)}
        ).json()
        assert point["prediction_kwh"] == pytest.approx(single["prediction_kwh"])
        row = features[features["timestamp"] == stamps[offset]]
        expected = max(float(service.model.predict(row)[0]), 0.0)
        assert point["prediction_kwh"] == pytest.approx(expected)


def test_predict_batch_with_minimum_length_gives_one_prediction(
    client: TestClient, raw: pd.DataFrame
) -> None:
    """Avec exactement 97 observations, le lot contient une seule prévision."""
    response = client.post(
        "/predict/batch", json={"observations": _observations(raw, 300, 97)}
    )
    assert response.json()["n_predictions"] == 1


def test_predict_batch_rejects_invalid_input(
    client: TestClient, raw: pd.DataFrame
) -> None:
    """Le lot applique les mêmes règles : trop court ou troué = 422."""
    short = client.post(
        "/predict/batch", json={"observations": _observations(raw, 300, 50)}
    )
    assert short.status_code == 422
    assert "au moins 97" in short.json()["detail"]
    observations = _observations(raw, 300, 150)
    observations.pop(40)
    gap = client.post("/predict/batch", json={"observations": observations})
    assert gap.status_code == 422


def test_predict_batch_rejects_too_many_observations(client: TestClient) -> None:
    """Au-delà de 2 000 observations, la requête est refusée (protection mémoire)."""
    start = pd.Timestamp("2018-01-01 00:15")
    observations = [
        {
            "timestamp": (start + i * pd.Timedelta(minutes=15)).isoformat(),
            "usage_kwh": 1.0,
            "lagging_reactive_power_kvarh": 0.0,
            "leading_reactive_power_kvarh": 0.0,
            "lagging_power_factor": 90.0,
            "leading_power_factor": 100.0,
        }
        for i in range(2_001)
    ]
    response = client.post("/predict/batch", json={"observations": observations})
    assert response.status_code == 422


def test_predict_batch_updates_metrics(client: TestClient, raw: pd.DataFrame) -> None:
    """Le lot compte toutes ses prévisions et sa taille dans /metrics."""

    def predictions_total() -> float:
        for line in client.get("/metrics").text.splitlines():
            if line.startswith('steelwatt_predictions_total{model="ridge"'):
                return float(line.split()[-1])
        return 0.0

    before = predictions_total()
    client.post("/predict/batch", json={"observations": _observations(raw, 400, 106)})
    assert predictions_total() == before + 10
    text = client.get("/metrics").text
    assert "steelwatt_batch_size_count" in text
    assert (
        'steelwatt_prediction_latency_seconds_count{endpoint="predict_batch"}' in text
    )


def test_lstm_service_batch(raw: pd.DataFrame, features: pd.DataFrame) -> None:
    """Un LSTM servi prévoit en lot, et sa dernière prévision égale /predict."""
    lstm = LSTMForecaster(window=16, hidden_size=4, max_epochs=1, random_state=0)
    svc = ModelService(lstm.fit(features), FEATURES, {"champion": "lstm"})
    n = svc.required_observations + 9
    observations = _observations(raw, 450, n)
    results = svc.predict_batch(observations)
    assert len(results) == 10
    assert all(np.isfinite(r.value) for r in results)
    assert results[-1].value == pytest.approx(svc.predict(observations).value)


def test_missing_library_does_not_crash_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bibliothèque absente (ex. LSTM sans PyTorch) : le serveur démarre, 503."""

    def fail() -> ModelService:
        raise ModuleNotFoundError("No module named 'torch'")

    monkeypatch.setattr(ModelService, "from_files", staticmethod(fail))
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 503


def test_api_image_does_not_need_torch(tmp_path: Path) -> None:
    """L'image API (sans PyTorch) doit pouvoir importer l'application."""
    code = "import sys, steelwatt.api.main; print('torch' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"
