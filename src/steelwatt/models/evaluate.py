"""Étape DVC ``evaluate`` : mesure le champion sur la validation et la production.

python -m steelwatt.models.evaluate
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from matplotlib.figure import Figure

from steelwatt.features.build import CURRENT_USAGE, TARGET, TARGET_TIMESTAMP
from steelwatt.models.metrics import gain_vs_baseline, regression_metrics
from steelwatt.models.predict import predict_with_history

DEFAULT_DATA_DIR = Path("data/processed")
DEFAULT_MODEL = Path("models/model.joblib")
DEFAULT_METRICS = Path("reports/metrics.json")
DEFAULT_PLOT = Path("reports/figures/pred_vs_actual.png")
PLOT_DAYS = 7


def evaluate_split(model, data: pd.DataFrame, history: pd.DataFrame = None) -> dict:
    """Métriques du modèle et de la persistance sur une période."""
    y_true = data[TARGET]
    metrics = regression_metrics(y_true, predict_with_history(model, data, history))
    persistence_mae = regression_metrics(y_true, data[CURRENT_USAGE])["mae"]
    metrics["persistence_mae"] = persistence_mae
    metrics["gain_vs_persistence"] = gain_vs_baseline(metrics["mae"], persistence_mae)
    metrics["n_rows"] = int(len(data))
    return metrics


def plot_predictions(
    model, data: pd.DataFrame, plot_path, history=None, days=PLOT_DAYS
):
    """Réel, prévision du champion et persistance sur les premiers jours."""
    stamp = data[TARGET_TIMESTAMP]
    keep = (stamp < stamp.min() + pd.Timedelta(days=days)).to_numpy()
    window = data[keep]
    pred = predict_with_history(model, data, history)[keep]

    fig = Figure(figsize=(11, 3.8))
    ax = fig.subplots()
    x = window[TARGET_TIMESTAMP]
    ax.plot(x, window[TARGET], color="#52514e", lw=1.4, label="Réel")
    ax.plot(x, pred, color="#2a78d6", lw=1.6, label="Champion")
    ax.plot(
        x,
        window[CURRENT_USAGE],
        color="#eb6834",
        lw=1.0,
        alpha=0.8,
        label="Persistance",
    )
    ax.set_ylabel("kWh / 15 min")
    ax.set_title(f"Prévision à t + 1 h — {days} premiers jours de validation")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    plot_path = Path(plot_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=110)


def evaluate_files(
    data_dir=DEFAULT_DATA_DIR,
    model_path=DEFAULT_MODEL,
    metrics_path=DEFAULT_METRICS,
    plot_path=DEFAULT_PLOT,
) -> dict:
    model = joblib.load(model_path)
    train = pd.read_parquet(Path(data_dir) / "train.parquet")
    val = pd.read_parquet(Path(data_dir) / "val.parquet")
    prod = pd.read_parquet(Path(data_dir) / "prod.parquet")
    report = {
        "val": evaluate_split(model, val, history=train),
        "prod": evaluate_split(model, prod, history=val),
    }
    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    plot_predictions(model, val, plot_path, history=train)
    for name, m in report.items():
        print(f"{name:4s} MAE={m['mae']:.3f} RMSE={m['rmse']:.3f} R2={m['r2']:.3f}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Évalue le champion.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--plot", type=Path, default=DEFAULT_PLOT)
    args = parser.parse_args(argv)
    evaluate_files(args.data_dir, args.model, args.metrics, args.plot)


if __name__ == "__main__":
    main()
