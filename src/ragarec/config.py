"""Dataset location and paths used across the project."""

import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("RAGAREC_DATA", "data"))
RAW_DIR = DATA_DIR / "raw"

# CompMusic Indian Art Music Raga Recognition Dataset (features), CC BY 4.0.
DATASET_URL = (
    "https://zenodo.org/record/7278506/files/"
    "Indian%20Art%20Music%20Raga%20Recognition%20Dataset%20%28features%29.zip?download=1"
)
EXPECTED_RECORDINGS = 480
