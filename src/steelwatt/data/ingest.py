"""Étape DVC ``ingest`` : télécharge le dataset UCI Steel Industry Energy Consumption.

python -m steelwatt.data.ingest [--force]
"""

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

UCI_DATASET_ID = 851
UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/851/"
    "steel+industry+energy+consumption.zip"
)
DEFAULT_OUTPUT = Path("data/raw/steel_industry_data.csv")


def fetch_from_ucimlrepo() -> pd.DataFrame:
    from ucimlrepo import fetch_ucirepo

    print(f"Téléchargement via ucimlrepo (id={UCI_DATASET_ID})")
    return fetch_ucirepo(id=UCI_DATASET_ID).data.original.copy()


def fetch_from_zip() -> pd.DataFrame:
    print(f"Téléchargement de l'archive officielle : {UCI_ZIP_URL}")
    with urllib.request.urlopen(UCI_ZIP_URL, timeout=60) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        csv_names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise FileNotFoundError(f"Aucun CSV dans l'archive {UCI_ZIP_URL}")
        with archive.open(csv_names[0]) as handle:
            return pd.read_csv(handle)


def download_dataset() -> pd.DataFrame:
    """Essaie ucimlrepo, puis l'archive zip si l'API ne répond pas."""
    try:
        return fetch_from_ucimlrepo()
    except Exception as exc:  # noqa: BLE001
        print(f"Échec ucimlrepo ({exc}), repli sur l'archive zip")
        return fetch_from_zip()


def ingest(output_path=DEFAULT_OUTPUT, force: bool = False) -> Path:
    """Écrit le CSV brut, sans retélécharger s'il existe déjà."""
    output_path = Path(output_path)
    if output_path.exists() and output_path.stat().st_size > 0 and not force:
        print(f"{output_path} existe déjà, téléchargement ignoré")
        return output_path
    df = download_dataset()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Fins de ligne LF : le hash DVC est le même sous Windows et Linux.
    df.to_csv(output_path, index=False, lineterminator="\n")
    print(f"Dataset écrit : {output_path} ({len(df)} lignes)")
    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Télécharge le dataset UCI.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    ingest(args.output, force=args.force)


if __name__ == "__main__":
    main()
