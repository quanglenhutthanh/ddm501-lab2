"""
Configuration settings for ML Pipeline.

Every value that differs between machines can be set with an environment variable.
"""

import os
from pathlib import Path

# =============================================================================
# Paths
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", BASE_DIR / "models"))
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", BASE_DIR / "artifacts"))
REPORTS_DIR = BASE_DIR / "reports"

# Intermediate files, one folder per pipeline run
RUNS_DIR = Path(os.getenv("PIPELINE_RUNS_DIR", DATA_DIR / "runs"))

# =============================================================================
# MLflow Configuration
# =============================================================================
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "movie-rating-prediction")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "movie-rating-model")
CHAMPION_ALIAS = "champion"

# By default MLflow retries a dead server for several minutes
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "3")

# =============================================================================
# Data Configuration
# =============================================================================
DATASET_NAME = "ml-100k"  # MovieLens 100K
DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATASET_ZIP_MD5 = "0e33842e24a9c977be4e0107933c0723"  # Published by GroupLens

# A rating file to use instead of MovieLens 100K, for example next week's export
RATINGS_PATH = os.getenv("RATINGS_PATH") or None

RATING_SCALE = (1, 5)
MIN_RATINGS = int(os.getenv("MIN_RATINGS", 10_000))

TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5

# =============================================================================
# Model Configuration
# =============================================================================
# Available model types: 'svd', 'nmf', 'knn', and 'baseline' as a reference
DEFAULT_MODEL_TYPE = "svd"

# Hyperparameters used by the pipeline and the weekly DAG: for each model type, the
# configuration with the lowest cross-validation RMSE in reports/experiments.csv
MODEL_CONFIGS = {
    "svd": {
        "n_factors": 100,
        "n_epochs": 50,
        "lr_all": 0.005,
        "reg_all": 0.1,
    },
    "nmf": {
        "n_factors": 15,
        "n_epochs": 100,
    },
    "knn": {
        "k": 40,
        "sim_options": {
            "name": "msd",
            "user_based": False,
        },
    },
    "baseline": {},
}

# Model types trained by the weekly DAG
PIPELINE_MODEL_TYPES = ["svd", "nmf", "knn"]

# =============================================================================
# Experiment Configurations for Hyperparameter Tuning
# =============================================================================
# Most neighbouring rows differ in one setting, so its effect can be read directly
EXPERIMENT_CONFIGS = [
    # Reference: global mean plus user and movie biases, no personal taste
    {"model_type": "baseline"},

    # SVD: factors, then epochs, then regularization
    {"model_type": "svd", "n_factors": 50, "n_epochs": 20, "lr_all": 0.005, "reg_all": 0.02},
    {"model_type": "svd", "n_factors": 100, "n_epochs": 20, "lr_all": 0.005, "reg_all": 0.02},
    {"model_type": "svd", "n_factors": 100, "n_epochs": 50, "lr_all": 0.005, "reg_all": 0.02},
    {"model_type": "svd", "n_factors": 100, "n_epochs": 50, "lr_all": 0.005, "reg_all": 0.1},

    # NMF: factors, then epochs
    {"model_type": "nmf", "n_factors": 15, "n_epochs": 50},
    {"model_type": "nmf", "n_factors": 50, "n_epochs": 50},
    {"model_type": "nmf", "n_factors": 15, "n_epochs": 100},

    # KNN: neighbours, then similarity measure, then user-based or item-based
    {"model_type": "knn", "k": 20, "sim_options": {"name": "cosine", "user_based": True}},
    {"model_type": "knn", "k": 40, "sim_options": {"name": "cosine", "user_based": True}},
    {"model_type": "knn", "k": 40, "sim_options": {"name": "msd", "user_based": True}},
    {"model_type": "knn", "k": 40, "sim_options": {"name": "msd", "user_based": False}},
]

# =============================================================================
# Airflow Configuration
# =============================================================================
AIRFLOW_DAG_ID = "ml_training_pipeline"
AIRFLOW_SCHEDULE = "0 2 * * 0"  # Every Sunday at 02:00
AIRFLOW_TIMEZONE = "Asia/Ho_Chi_Minh"
