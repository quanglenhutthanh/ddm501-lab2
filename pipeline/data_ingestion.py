"""
Data Ingestion Stage for ML Pipeline.

This module handles:
- Downloading MovieLens 100K, or taking a rating file given by path
- Reading ratings with IDs as strings
- Splitting data into train/test sets

The split is made on plain tables, so the Airflow tasks and the command line
scripts get exactly the same rows in the same order.
"""

import hashlib
import io
import logging
import os
import shutil
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from surprise import Dataset, Reader

from pipeline.config import (
    DATA_DIR,
    DATASET_NAME,
    DATASET_URL,
    DATASET_ZIP_MD5,
    RANDOM_STATE,
    RATING_SCALE,
    RATINGS_PATH,
    TEST_SIZE,
)
from pipeline.exceptions import DataIngestionError

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

# Column order of the MovieLens u.data file, which has no header
COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]
RATINGS_MEMBER = "ml-100k/u.data"
DOWNLOAD_ATTEMPTS = 3
DOWNLOAD_TIMEOUT_SECONDS = 60


# =============================================================================
# Files
# =============================================================================
def write_atomic(path: PathLike, content: bytes) -> Path:
    """Write a file in one step, so that readers never see a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as f:
            f.write(content)
        os.chmod(temp_name, 0o644)
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return path


def compute_sha256(path: PathLike) -> str:
    """Return the SHA-256 of a file, used to tell which data a model was trained on."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# =============================================================================
# Ingestion
# =============================================================================
def _download_zip(attempts: int = DOWNLOAD_ATTEMPTS, wait_seconds: float = 2.0) -> bytes:
    """Download the MovieLens archive, retrying a limited number of times."""
    last_error: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            logger.info("Downloading %s (attempt %d/%d)", DATASET_URL, attempt, attempts)
            with urllib.request.urlopen(DATASET_URL, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
                content = response.read()
            if hashlib.md5(content).hexdigest() != DATASET_ZIP_MD5:
                raise DataIngestionError("The downloaded file does not match its checksum")
            return content
        except (OSError, DataIngestionError) as e:
            last_error = e
            logger.warning("Download failed: %s", e)
            if attempt < attempts:
                time.sleep(wait_seconds * attempt)
    raise DataIngestionError(
        f"Could not download {DATASET_URL} after {attempts} attempts: {last_error}"
    ) from last_error


def fetch_movielens(data_dir: PathLike = DATA_DIR) -> Path:
    """
    Return the path of the MovieLens rating file, downloading it if needed.

    The archive is kept and checked against its published checksum, so a valid
    copy is never downloaded twice and a damaged one is replaced.
    """
    zip_path = Path(data_dir) / f"{DATASET_NAME}.zip"
    if zip_path.exists() and hashlib.md5(zip_path.read_bytes()).hexdigest() == DATASET_ZIP_MD5:
        logger.info("Using the dataset already in %s", zip_path)
        content = zip_path.read_bytes()
    else:
        content = _download_zip()
        write_atomic(zip_path, content)

    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        return write_atomic(Path(data_dir) / RATINGS_MEMBER, archive.read(RATINGS_MEMBER))


def ingest_ratings(
    source_path: Optional[PathLike] = None, output_dir: Optional[PathLike] = None
) -> Path:
    """
    Get the raw rating file for one pipeline run.

    Args:
        source_path: Rating file to use. Defaults to RATINGS_PATH, then MovieLens 100K
        output_dir: If given, the file is copied there, so that a source file
            replaced during the run cannot change its data

    Returns:
        Path of the rating file

    Raises:
        DataIngestionError: If the file does not exist or cannot be downloaded
    """
    source_path = source_path or RATINGS_PATH
    path = Path(source_path) if source_path else fetch_movielens()
    if not path.is_file():
        raise DataIngestionError(f"Rating file not found: {path}")
    if output_dir is None:
        return path

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"ratings{path.suffix}"
    shutil.copyfile(path, target)
    logger.info("Ratings copied from %s to %s", path, target)
    return target


def load_ratings(path: PathLike) -> pd.DataFrame:
    """
    Read a rating file: CSV with a header, or MovieLens format (tabs, no header).

    IDs stay strings, as in Lab 1. Surprise would treat an int ID as an unknown
    user or movie, without any error. Values are not checked here: a rating that
    is not a number becomes empty, and validate_ratings() reports it.
    """
    path = Path(path)
    try:
        if path.suffix == ".csv":
            ratings = pd.read_csv(path, dtype=str)
        else:
            ratings = pd.read_csv(path, sep="\t", header=None, dtype=str)
            ratings = ratings.iloc[:, : len(COLUMNS)]
            ratings.columns = COLUMNS[: ratings.shape[1]]
    except (OSError, ValueError) as e:
        # pandas parsing errors are subclasses of ValueError
        raise DataIngestionError(f"Could not read rating file {path}: {e}") from e

    if "rating" in ratings.columns:
        ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
    return ratings


# =============================================================================
# Surprise objects
# =============================================================================
def build_dataset(ratings: pd.DataFrame) -> Dataset:
    """Turn a rating table into a Surprise dataset."""
    reader = Reader(rating_scale=RATING_SCALE)
    return Dataset.load_from_df(ratings[["user_id", "movie_id", "rating"]], reader)


def build_testset(ratings: pd.DataFrame) -> List[Tuple[str, str, float]]:
    """Turn a rating table into the list of tuples that Surprise expects."""
    return list(ratings[["user_id", "movie_id", "rating"]].itertuples(index=False, name=None))


def split_ratings(
    ratings: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a rating table at random. The same rows and seed always give the same split."""
    order = np.random.RandomState(random_state).permutation(len(ratings))
    n_test = int(np.ceil(len(ratings) * test_size))
    test, train = ratings.iloc[order[:n_test]], ratings.iloc[order[n_test:]]
    return train.reset_index(drop=True), test.reset_index(drop=True)


def load_data(dataset_name: str = DATASET_NAME, source_path: Optional[PathLike] = None) -> Any:
    """
    Load, validate and clean the ratings.

    Args:
        dataset_name: Only 'ml-100k' is supported
        source_path: Rating file to use instead of MovieLens 100K

    Returns:
        Surprise Dataset object
    """
    # Imported here because preprocessing imports this module
    from pipeline.preprocessing import clean_ratings
    from pipeline.validation import validate_ratings

    if dataset_name != DATASET_NAME:
        raise ValueError(f"Unknown dataset: {dataset_name}. Supported: {DATASET_NAME}")

    ratings = load_ratings(ingest_ratings(source_path))
    validate_ratings(ratings)
    return build_dataset(clean_ratings(ratings))


def split_data(
    data: Any, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE
) -> Tuple[Any, Any]:
    """
    Split data into training and test sets.

    Args:
        data: Surprise Dataset object
        test_size: Proportion of data for testing (default: 0.2)
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (trainset, testset)
    """
    train, test = split_ratings(data.df, test_size, random_state)
    logger.info("Split: %d training ratings, %d test ratings", len(train), len(test))
    return build_dataset(train).build_full_trainset(), build_testset(test)


def get_data_stats(data: Any) -> dict:
    """
    Get basic statistics about the dataset.

    Args:
        data: Surprise Dataset object

    Returns:
        Dictionary with dataset statistics
    """
    trainset = data.build_full_trainset()
    stats = {
        "n_users": trainset.n_users,
        "n_items": trainset.n_items,
        "n_ratings": trainset.n_ratings,
        "rating_scale": tuple(trainset.rating_scale),
        "global_mean": float(trainset.global_mean),
    }
    logger.info("Dataset statistics: %s", stats)
    return stats


def load_and_split(
    dataset_name: str = DATASET_NAME,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    source_path: Optional[PathLike] = None,
) -> Tuple[Any, Any, dict]:
    """
    Load and split data in one call.

    Args:
        dataset_name: Name of the dataset to load
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility
        source_path: Rating file to use instead of MovieLens 100K

    Returns:
        Tuple of (trainset, testset, stats). The stats include the SHA-256 of
        the raw file, which train_model() callers store as a run tag.
    """
    path = ingest_ratings(source_path)
    data = load_data(dataset_name, path)
    stats = get_data_stats(data)
    stats["data_sha256"] = compute_sha256(path)
    trainset, testset = split_data(data, test_size, random_state)
    return trainset, testset, stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    load_and_split()
