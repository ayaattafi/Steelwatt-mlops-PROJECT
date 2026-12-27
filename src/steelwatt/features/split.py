"""Découpage temporel train / validation / production (étape DVC ``split``).

Le découpage se fait sur l'horodatage de la **cible** : aucune cible d'un jeu
ne tombe dans la période d'un autre. Les features d'une ligne de validation
peuvent s'appuyer sur des mesures d'août, ce qui est légitime (passé connu).

Usage ::

    python -m steelwatt.features.split [--input ...] [--output-dir ...]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from steelwatt.features.build import TARGET_TIMESTAMP
from steelwatt.params import DEFAULT_PARAMS, load_params

logger = logging.getLogger(__name__)

DEFAULT_INPUT: Path = Path("data/processed/features.parquet")
DEFAULT_OUTPUT_DIR: Path = Path("data/processed")
SPLITS: tuple[str, ...] = ("train", "val", "prod")


def split_by_time(
    features: pd.DataFrame, train_end: str, val_end: str
) -> dict[str, pd.DataFrame]:
    """Découpe la table de features par période, sans mélange aléatoire.

    Args:
        features: Table produite par ``build_features``.
        train_end: Première date (exclue de l'entraînement) de la validation.
        val_end: Première date de la période de production.

    Returns:
        Un dictionnaire ``{"train": ..., "val": ..., "prod": ...}``.

    Raises:
        ValueError: Si ``train_end`` n'est pas antérieure à ``val_end``.
    """
    start_val, start_prod = pd.Timestamp(train_end), pd.Timestamp(val_end)
    if start_val >= start_prod:
        raise ValueError("train_end doit être antérieure à val_end")
    stamp = features[TARGET_TIMESTAMP]
    masks = {
        "train": stamp < start_val,
        "val": (stamp >= start_val) & (stamp < start_prod),
        "prod": stamp >= start_prod,
    }
    return {name: features[mask].reset_index(drop=True) for name, mask in masks.items()}


def split_file(
    input_path: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    params_path: Path = DEFAULT_PARAMS,
) -> dict[str, pd.DataFrame]:
    """Lit les features, les découpe et écrit un Parquet par période.

    Args:
        input_path: Table de features en Parquet.
        output_dir: Dossier de sortie (``train/val/prod.parquet``).
        params_path: Fichier ``params.yaml``.

    Returns:
        Les trois jeux de données écrits.
    """
    params = load_params(params_path)["split"]
    parts = split_by_time(
        pd.read_parquet(input_path), params["train_end"], params["val_end"]
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        part.to_parquet(output_dir / f"{name}.parquet", index=False)
        logger.info(
            "%-5s : %6d lignes (%s -> %s)",
            name,
            len(part),
            part[TARGET_TIMESTAMP].min(),
            part[TARGET_TIMESTAMP].max(),
        )
    return parts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Analyse les arguments de la ligne de commande.

    Args:
        argv: Liste d'arguments (``None`` = ``sys.argv``).

    Returns:
        Les arguments analysés.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée CLI de l'étape ``split``.

    Args:
        argv: Liste d'arguments (``None`` = ``sys.argv``).
    """
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s"
    )
    args = parse_args(argv)
    split_file(args.input, args.output_dir, args.params)


if __name__ == "__main__":
    main()
