"""Lecture de params.yaml."""

from pathlib import Path

import yaml


def load_params(path="params.yaml") -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)
