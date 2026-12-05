from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
HOLDOUT_PATH = PROJECT_ROOT / "data" / "processed" / "holdout.csv"
TARGET = "Survived"
RANDOM_STATE = 42
