"""Détection de dérive : KS et PSI (numériques), χ² (catégorielles), rapport Evidently."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from steelwatt.features.build import (
    CURRENT_USAGE,
    TARGET,
    TARGET_TIMESTAMP,
    get_feature_columns,
)
from steelwatt.models.metrics import regression_metrics

PSI_BINS: int = 10
PSI_EPSILON: float = 1e-4
PREDICTION: str = "prediction"


def psi(reference: pd.Series, current: pd.Series, bins: int = PSI_BINS) -> float:
    """Population Stability Index sur des classes de quantiles de la référence."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, PSI_EPSILON, None), np.clip(cur, PSI_EPSILON, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def numeric_drift(
    reference: pd.Series, current: pd.Series, psi_threshold: float, p_value: float
) -> dict[str, Any]:
    """Une feature numérique dérive si l'écart est significatif (KS) et large (PSI)."""
    p = float(ks_2samp(reference, current).pvalue)
    score = psi(reference, current)
    return {
        "type": "numeric",
        "ks_p_value": p,
        "psi": score,
        "drifted": bool(p < p_value and score >= psi_threshold),
    }


def categorical_drift(
    reference: pd.Series, current: pd.Series, p_value: float
) -> dict[str, Any]:
    """Une feature catégorielle dérive si le test du χ² est significatif."""
    counts = pd.concat(
        [reference.value_counts(), current.value_counts()], axis=1
    ).fillna(0)
    p = float(chi2_contingency(counts.to_numpy())[1])
    return {"type": "categorical", "chi2_p_value": p, "drifted": bool(p < p_value)}


def load_batches(production_dir: Path, window_days: int) -> pd.DataFrame:
    """Concatène les derniers jours archivés par le flux de production."""
    paths = sorted(Path(production_dir).glob("*.parquet"))[-window_days:]
    if not paths:
        raise FileNotFoundError(f"Aucun lot de production dans {production_dir}")
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    feature_params: dict[str, Any],
    psi_threshold: float,
    p_value: float,
) -> dict[str, Any]:
    """Compare chaque feature du lot courant à la période d'entraînement."""
    numeric, categorical = get_feature_columns(
        feature_params["lags"],
        feature_params["rolling_window"],
        feature_params["use_load_type"],
    )
    features = {
        c: numeric_drift(reference[c], current[c], psi_threshold, p_value)
        for c in numeric
    } | {c: categorical_drift(reference[c], current[c], p_value) for c in categorical}
    drifted = sorted(name for name, f in features.items() if f["drifted"])
    report: dict[str, Any] = {
        "window_start": str(current[TARGET_TIMESTAMP].min()),
        "window_end": str(current[TARGET_TIMESTAMP].max()),
        "n_reference": int(len(reference)),
        "n_current": int(len(current)),
        "drift_share": len(drifted) / len(features),
        "drifted_features": drifted,
        "features": features,
    }
    if PREDICTION in current:
        report["mae"] = regression_metrics(current[TARGET], current[PREDICTION])["mae"]
        report["persistence_mae"] = regression_metrics(
            current[TARGET], current[CURRENT_USAGE]
        )["mae"]
    return report


def save_evidently_report(
    reference: pd.DataFrame, current: pd.DataFrame, columns: list[str], path: Path
) -> None:
    """Écrit le tableau de bord HTML de dérive d'Evidently."""
    from evidently import Report
    from evidently.presets import DataDriftPreset

    snapshot = Report([DataDriftPreset()]).run(current[columns], reference[columns])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(path))
