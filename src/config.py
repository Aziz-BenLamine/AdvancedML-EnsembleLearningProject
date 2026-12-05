"""Project-wide reproducibility and path settings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "datasets" / "raw"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
