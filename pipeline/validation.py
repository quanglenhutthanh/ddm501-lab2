"""
Data Validation Stage for ML Pipeline.

Bad data raises an exception, so that no model is trained on it.
"""

import logging
from typing import Any, Dict

import pandas as pd

from pipeline.config import MIN_RATINGS, RATING_SCALE
from pipeline.exceptions import DataValidationError

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["user_id", "movie_id", "rating"]


def validate_ratings(ratings: pd.DataFrame, min_ratings: int = MIN_RATINGS) -> Dict[str, Any]:
    """
    Check the quality of the raw ratings.

    All problems are collected first, so one run shows everything that needs fixing.

    Args:
        ratings: Ratings as returned by load_ratings()
        min_ratings: Smallest number of rows accepted

    Returns:
        Dictionary with basic statistics of the valid data

    Raises:
        DataValidationError: If any check fails
    """
    missing_columns = [name for name in REQUIRED_COLUMNS if name not in ratings.columns]
    if missing_columns:
        # The other checks need these columns
        raise DataValidationError(f"Missing columns: {', '.join(missing_columns)}")

    issues = []

    if len(ratings) < min_ratings:
        issues.append(f"Only {len(ratings)} rows, at least {min_ratings} are required")

    for column in ("user_id", "movie_id"):
        values = ratings[column]
        empty = values.isna() | (values.astype(str).str.strip() == "")
        if empty.any():
            issues.append(f"{int(empty.sum())} empty values in {column}")
        # Surprise treats the int 196 and the string "196" as different users
        if not values.dropna().map(lambda value: isinstance(value, str)).all():
            issues.append(f"{column} contains values that are not strings")

    rating = pd.to_numeric(ratings["rating"], errors="coerce")
    if rating.isna().any():
        issues.append(f"{int(rating.isna().sum())} ratings are empty or not a number")

    low, high = RATING_SCALE
    out_of_range = rating.notna() & ~rating.between(low, high)
    if out_of_range.any():
        issues.append(f"{int(out_of_range.sum())} ratings outside {low}-{high}")

    pairs = ratings[["user_id", "movie_id"]].astype(str).apply(lambda column: column.str.strip())
    duplicates = int(pairs.duplicated().sum())
    if duplicates:
        issues.append(f"{duplicates} repeated user-movie pairs")

    if issues:
        raise DataValidationError("Data validation failed: " + "; ".join(issues))

    report = {
        "n_ratings": len(ratings),
        "n_users": int(pairs["user_id"].nunique()),
        "n_movies": int(pairs["movie_id"].nunique()),
        "mean_rating": float(rating.mean()),
    }
    logger.info("Data validation passed: %s", report)
    return report
