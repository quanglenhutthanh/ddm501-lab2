"""
Shared test setup.

The tests need no network and no MLflow server: they use a small generated
rating file and an MLflow SQLite database, both in a temporary folder.
"""

import os
import tempfile
from pathlib import Path

# Set before any pipeline module is imported, because config.py reads them once
_TEMP_DIR = tempfile.TemporaryDirectory(prefix="lab2-tests-")
TEMP_PATH = Path(_TEMP_DIR.name)
os.environ["DATA_DIR"] = str(TEMP_PATH / "data")
os.environ["ARTIFACTS_DIR"] = str(TEMP_PATH / "artifacts")
os.environ["PIPELINE_RUNS_DIR"] = str(TEMP_PATH / "runs")
os.environ["RATINGS_PATH"] = str(TEMP_PATH / "ratings.csv")
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{TEMP_PATH / 'mlflow.db'}"
os.environ["MIN_RATINGS"] = "500"
os.environ["MPLBACKEND"] = "Agg"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402


def make_ratings(n_users=40, n_movies=40, share=0.6, seed=0):
    """Generate ratings with user and movie effects, so models have something to learn."""
    rng = np.random.RandomState(seed)
    user_bias, movie_bias = rng.normal(0, 0.6, n_users), rng.normal(0, 0.6, n_movies)
    rows = [
        (str(u + 1), str(m + 1), float(np.clip(round(3.5 + user_bias[u] + movie_bias[m]), 1, 5)))
        for u in range(n_users)
        for m in range(n_movies)
        if rng.rand() < share
    ]
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating"])


make_ratings().to_csv(os.environ["RATINGS_PATH"], index=False)


@pytest.fixture
def ratings():
    """Valid generated ratings."""
    return make_ratings()


@pytest.fixture
def split():
    """The generated ratings as (trainset, testset, stats)."""
    from pipeline.data_ingestion import load_and_split

    return load_and_split()


@pytest.fixture
def mlflow_db(tmp_path, monkeypatch):
    """A new, empty MLflow database for one test."""
    import mlflow

    from pipeline.training import setup_mlflow

    monkeypatch.chdir(tmp_path)  # Artifacts go to ./mlruns
    previous = mlflow.get_tracking_uri()
    setup_mlflow(f"sqlite:///{tmp_path / 'mlflow.db'}")
    yield
    while mlflow.active_run():
        mlflow.end_run()
    mlflow.set_tracking_uri(previous)
