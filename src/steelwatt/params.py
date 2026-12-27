"""Lecture des paramètres du pipeline (``params.yaml``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_PARAMS: Path = Path("params.yaml")


def load_params(path: Path = DEFAULT_PARAMS) -> dict[str, Any]:
    """Charge le fichier de paramètres YAML.

    Args:
        path: Chemin du fichier ``params.yaml``.

    Returns:
        Les paramètres sous forme de dictionnaire.
    """
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)
