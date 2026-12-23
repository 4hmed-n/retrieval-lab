#!/usr/bin/env python
"""Fetch the BEIR scifact dataset for benchmarking.

Downloads the scifact dataset from the BEIR project and extracts it to data/.
The dataset contains scientific claims and their supporting/refuting abstracts.

Usage:
    python scripts/fetch_scifact.py

The dataset is NOT committed to the repo. Run this script to download it.
"""

import zipfile
from pathlib import Path
from urllib.request import urlretrieve

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
DATA_DIR = Path(__file__).parent.parent / "data"


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    zip_path = DATA_DIR / "scifact.zip"

    print(f"Downloading scifact dataset from {BEIR_URL}...")
    urlretrieve(BEIR_URL, zip_path)

    print(f"Extracting to {DATA_DIR}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)

    zip_path.unlink()
    print("Done. Dataset available at data/scifact/")


if __name__ == "__main__":
    main()
