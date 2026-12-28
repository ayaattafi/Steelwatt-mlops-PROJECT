"""Prévision avec contexte passé, commune à tous les modèles.

Les modèles tabulaires (Ridge, forêt, XGBoost) n'ont besoin que de la ligne à
prévoir : ses retards résument déjà le passé. Les modèles de séries temporelles
(LSTM, ARIMA) lisent eux-mêmes les observations précédentes : pour prévoir la
première ligne d'une période, il leur faut les dernières lignes de la période
d'avant. Ce contexte vient toujours du **passé** : aucune information future
n'est utilisée.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from steelwatt.data.validate import STEP
from steelwatt.features.build import TIMESTAMP


def check_regular(frame: pd.DataFrame) -> None:
    """Vérifie que les lignes se suivent toutes au pas de 15 min.

    Une fenêtre glissante n'a de sens que si les lignes sont consécutives :
    un trou ou un désordre fausserait silencieusement les prévisions.

    Args:
        frame: Lignes ordonnées avec la colonne ``timestamp``.

    Raises:
        ValueError: Si un écart entre deux lignes diffère de 15 min.
    """
    gaps = pd.to_datetime(frame[TIMESTAMP]).diff().iloc[1:]
    if not (gaps == STEP).all():
        raise ValueError("Les lignes ne se suivent pas au pas régulier de 15 min.")


def predict_split(
    model: Any, data: pd.DataFrame, history: pd.DataFrame | None = None
) -> np.ndarray:
    """Prévoit chaque ligne de ``data`` en fournissant le contexte nécessaire.

    Args:
        model: Modèle entraîné ; ``requires_context`` (0 par défaut) indique
            combien de lignes passées il doit lire avant la première prévision.
        data: Période à prévoir.
        history: Période qui précède immédiatement ``data``.

    Returns:
        Une prévision par ligne de ``data``.
    """
    context = getattr(model, "requires_context", 0)
    frame = data
    if context and history is not None and len(history) > 0:
        frame = pd.concat([history.tail(context), data], ignore_index=True)
    pred = np.asarray(model.predict(frame), dtype=float)
    return pred[len(frame) - len(data) :]
