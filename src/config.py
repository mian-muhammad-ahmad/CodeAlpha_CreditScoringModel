from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Folder paths
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Dataset path
DATASET_PATH = DATA_DIR / "german_credit_data.csv"

# Create folders if they don't exist
MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)