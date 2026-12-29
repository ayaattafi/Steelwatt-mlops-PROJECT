"""Étape DVC ``split`` : découpage temporel train / validation / production.

Le découpage se fait sur l'horodatage de la cible, sans mélange aléatoire.

    python -m steelwatt.features.split
"""

import argparse
from pathlib import Path

import pandas as pd

from steelwatt.features.build import TARGET_TIMESTAMP
from steelwatt.params import load_params

DEFAULT_INPUT = Path("data/processed/features.parquet")
DEFAULT_OUTPUT_DIR = Path("data/processed")


def split_by_time(features: pd.DataFrame, train_end: str, val_end: str) -> dict:
    """Renvoie {"train": ..., "val": ..., "prod": ...} selon la date de la cible."""
    start_val, start_prod = pd.Timestamp(train_end), pd.Timestamp(val_end)
    if start_val >= start_prod:
        raise ValueError("train_end doit être antérieure à val_end")
    stamp = features[TARGET_TIMESTAMP]
    train = features[stamp < start_val]
    val = features[(stamp >= start_val) & (stamp < start_prod)]
    prod = features[stamp >= start_prod]
    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "prod": prod.reset_index(drop=True),
    }


def split_file(
    input_path=DEFAULT_INPUT, output_dir=DEFAULT_OUTPUT_DIR, params_path="params.yaml"
):
    p = load_params(params_path)["split"]
    parts = split_by_time(pd.read_parquet(input_path), p["train_end"], p["val_end"])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        part.to_parquet(output_dir / f"{name}.parquet", index=False)
        print(f"{name:5s} : {len(part):6d} lignes")
    return parts


def main(argv=None):
    parser = argparse.ArgumentParser(description="Découpe les features par période.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args(argv)
    split_file(args.input, args.output_dir, args.params)


if __name__ == "__main__":
    main()
