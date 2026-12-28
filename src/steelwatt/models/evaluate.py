"""Évaluation du champion (étape DVC ``evaluate``).

Le champion est mesuré sur la validation (septembre – octobre), qui a servi à
le choisir, et sur la période de production (novembre – décembre), jamais vue.
Chaque score est comparé à la persistance naïve sur les mêmes lignes. Un
graphique réel vs prévu sur la première semaine de validation est produit.

Si le champion est un modèle de séries temporelles, il reçoit en plus la fin
de la période précédente comme contexte (le train avant la validation, la
validation avant la production) : uniquement du passé.

Usage ::

    python -m steelwatt.models.evaluate [--model ...] [--metrics ...] [--plot ...]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from steelwatt.features.build import CURRENT_USAGE, TARGET, TARGET_TIMESTAMP
from steelwatt.models.context import predict_split
from steelwatt.models.metrics import gain_vs_baseline, regression_metrics

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR: Path = Path("data/processed")
DEFAULT_MODEL: Path = Path("models/model.joblib")
DEFAULT_METRICS: Path = Path("reports/metrics.json")
DEFAULT_PLOT: Path = Path("reports/figures/pred_vs_actual.png")
PLOT_DAYS: int = 7


def evaluate_split(
    model: Any, data: pd.DataFrame, history: pd.DataFrame | None = None
) -> dict[str, float]:
    """Mesure le modèle et la persistance sur un jeu de données.

    Args:
        model: Modèle entraîné.
        data: Features et cible.
        history: Période qui précède ``data`` (contexte des séries temporelles).

    Returns:
        MAE, RMSE, R², MAPE du modèle, MAE de la persistance et gain relatif.
    """
    y_true = data[TARGET]
    metrics = regression_metrics(y_true, predict_split(model, data, history))
    baseline = regression_metrics(y_true, data[CURRENT_USAGE])
    metrics["persistence_mae"] = baseline["mae"]
    metrics["gain_vs_persistence"] = gain_vs_baseline(metrics["mae"], baseline["mae"])
    metrics["n_rows"] = int(len(data))
    return metrics


def plot_predictions(
    model: Any,
    data: pd.DataFrame,
    plot_path: Path,
    history: pd.DataFrame | None = None,
    days: int = PLOT_DAYS,
) -> None:
    """Trace la consommation réelle, la prévision et la persistance.

    Args:
        model: Modèle entraîné.
        data: Jeu de données ordonné dans le temps.
        plot_path: Fichier PNG de sortie.
        history: Période qui précède ``data`` (contexte des séries temporelles).
        days: Nombre de jours affichés depuis le début du jeu.
    """
    stamp = data[TARGET_TIMESTAMP]
    keep = (stamp < stamp.min() + pd.Timedelta(days=days)).to_numpy()
    window = data[keep]
    pred = np.asarray(predict_split(model, data, history))[keep]
    fig = Figure(figsize=(11, 3.8))
    ax = fig.subplots()
    ax.plot(
        window[TARGET_TIMESTAMP], window[TARGET], color="#52514e", lw=1.4, label="Réel"
    )
    ax.plot(
        window[TARGET_TIMESTAMP],
        pred,
        color="#2a78d6",
        lw=1.6,
        label="Champion",
    )
    ax.plot(
        window[TARGET_TIMESTAMP],
        window[CURRENT_USAGE],
        color="#eb6834",
        lw=1.0,
        alpha=0.8,
        label="Persistance",
    )
    ax.set_ylabel("kWh / 15 min")
    ax.set_title(f"Prévision à t + 1 h — {days} premiers jours de validation")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e5e0")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    plot_path = Path(plot_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=110)


def evaluate_files(
    data_dir: Path = DEFAULT_DATA_DIR,
    model_path: Path = DEFAULT_MODEL,
    metrics_path: Path = DEFAULT_METRICS,
    plot_path: Path = DEFAULT_PLOT,
) -> dict[str, Any]:
    """Évalue le champion sur validation et production et écrit les sorties.

    Args:
        data_dir: Dossier contenant ``train``, ``val`` et ``prod.parquet``.
        model_path: Champion sauvegardé (joblib).
        metrics_path: Fichier JSON des métriques.
        plot_path: Graphique réel vs prévu.

    Returns:
        Les métriques par période.
    """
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
    for name, metrics in report.items():
        logger.info(
            "%-4s MAE=%.3f RMSE=%.3f R2=%.3f (persistance MAE=%.3f, gain=%.1f %%)",
            name,
            metrics["mae"],
            metrics["rmse"],
            metrics["r2"],
            metrics["persistence_mae"],
            100 * metrics["gain_vs_persistence"],
        )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Analyse les arguments de la ligne de commande.

    Args:
        argv: Liste d'arguments (``None`` = ``sys.argv``).

    Returns:
        Les arguments analysés.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--plot", type=Path, default=DEFAULT_PLOT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée CLI de l'étape ``evaluate``.

    Args:
        argv: Liste d'arguments (``None`` = ``sys.argv``).
    """
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s"
    )
    args = parse_args(argv)
    evaluate_files(args.data_dir, args.model, args.metrics, args.plot)


if __name__ == "__main__":
    main()
