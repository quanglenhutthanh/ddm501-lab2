"""
Data Preprocessing Stage for ML Pipeline.

This module handles:
- Data cleaning
- Saving and loading the train/test split shared by the Airflow tasks
- Statistics of the training data

There is no feature engineering: collaborative filtering learns only from
(user, movie, rating) triples, and the models build their own latent features.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from pipeline.data_ingestion import (
    PathLike,
    build_dataset,
    build_testset,
    split_ratings,
    write_atomic,
)
from pipeline.exceptions import DataValidationError

logger = logging.getLogger(__name__)

TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"


def clean_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Keep the three columns the models use, trim IDs and sort the rows.

    Sorting makes the split depend on the ratings only, not on their order in the file.
    """
    cleaned = ratings[["user_id", "movie_id", "rating"]].copy()
    for column in ("user_id", "movie_id"):
        cleaned[column] = cleaned[column].str.strip()
    cleaned["rating"] = cleaned["rating"].astype(float)
    return cleaned.sort_values(["user_id", "movie_id"], kind="stable").reset_index(drop=True)


def save_split(ratings: pd.DataFrame, output_dir: PathLike) -> Path:
    """Clean and split validated ratings, and save both parts as CSV files."""
    output_dir = Path(output_dir)
    train, test = split_ratings(clean_ratings(ratings))
    for name, part in ((TRAIN_FILE, train), (TEST_FILE, test)):
        write_atomic(output_dir / name, part.to_csv(index=False).encode())
    return output_dir


def _read_part(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"user_id": str, "movie_id": str, "rating": float})


def load_split(split_dir: PathLike) -> Tuple[Any, List]:
    """Load the files written by save_split() as (trainset, testset)."""
    split_dir = Path(split_dir)
    trainset = build_dataset(_read_part(split_dir / TRAIN_FILE)).build_full_trainset()
    return trainset, build_testset(_read_part(split_dir / TEST_FILE))


def validate_trainset(trainset: Any) -> Dict[str, Any]:
    """
    Validate training set and return validation report.
    
    Args:
        trainset: Surprise trainset object
        
    Returns:
        Dictionary with validation results
    """
    validation_report = {
        "is_valid": True,
        "n_users": trainset.n_users,
        "n_items": trainset.n_items,
        "n_ratings": trainset.n_ratings,
        "issues": [],
    }
    
    # Check for minimum data requirements
    if trainset.n_users < 10:
        validation_report["is_valid"] = False
        validation_report["issues"].append("Too few users (< 10)")
    
    if trainset.n_items < 10:
        validation_report["is_valid"] = False
        validation_report["issues"].append("Too few items (< 10)")
    
    if trainset.n_ratings < 100:
        validation_report["is_valid"] = False
        validation_report["issues"].append("Too few ratings (< 100)")
    
    # Check rating scale
    min_rating, max_rating = trainset.rating_scale
    if min_rating < 0:
        validation_report["issues"].append(f"Negative ratings found (min: {min_rating})")
    
    logger.info(f"Validation report: {validation_report}")
    return validation_report


def validate_testset(testset: List) -> Dict[str, Any]:
    """
    Validate test set.
    
    Args:
        testset: List of (user_id, item_id, rating) tuples
        
    Returns:
        Dictionary with validation results
    """
    validation_report = {
        "is_valid": True,
        "n_ratings": len(testset),
        "issues": [],
    }
    
    if len(testset) < 10:
        validation_report["is_valid"] = False
        validation_report["issues"].append("Too few test ratings (< 10)")
    
    # Check for missing values
    for _, _, rating in testset:
        if rating is None or np.isnan(rating):
            validation_report["is_valid"] = False
            validation_report["issues"].append("Missing ratings found")
            break
    
    logger.info(f"Test set validation: {validation_report}")
    return validation_report


def get_rating_distribution(trainset: Any) -> Dict[str, Any]:
    """
    Calculate rating distribution statistics.
    
    Args:
        trainset: Surprise trainset object
        
    Returns:
        Dictionary with distribution statistics
    """
    ratings = []
    for uid in trainset.all_users():
        for iid, rating in trainset.ur[uid]:
            ratings.append(rating)
    
    ratings = np.array(ratings)
    
    distribution = {
        "mean": float(np.mean(ratings)),
        "std": float(np.std(ratings)),
        "min": float(np.min(ratings)),
        "max": float(np.max(ratings)),
        "median": float(np.median(ratings)),
        "q25": float(np.percentile(ratings, 25)),
        "q75": float(np.percentile(ratings, 75)),
    }
    
    logger.info(f"Rating distribution: mean={distribution['mean']:.2f}, std={distribution['std']:.2f}")
    return distribution


def get_user_activity_stats(trainset: Any) -> Dict[str, Any]:
    """
    Calculate user activity statistics.
    
    Args:
        trainset: Surprise trainset object
        
    Returns:
        Dictionary with user activity stats
    """
    user_ratings_counts = [len(trainset.ur[uid]) for uid in trainset.all_users()]
    user_ratings_counts = np.array(user_ratings_counts)
    
    stats = {
        "mean_ratings_per_user": float(np.mean(user_ratings_counts)),
        "median_ratings_per_user": float(np.median(user_ratings_counts)),
        "min_ratings_per_user": int(np.min(user_ratings_counts)),
        "max_ratings_per_user": int(np.max(user_ratings_counts)),
        "users_with_few_ratings": int(np.sum(user_ratings_counts < 5)),
    }
    
    logger.info(f"User activity stats: mean={stats['mean_ratings_per_user']:.1f} ratings/user")
    return stats


def get_item_popularity_stats(trainset: Any) -> Dict[str, Any]:
    """
    Calculate item popularity statistics.
    
    Args:
        trainset: Surprise trainset object
        
    Returns:
        Dictionary with item popularity stats
    """
    item_ratings_counts = [len(trainset.ir[iid]) for iid in trainset.all_items()]
    item_ratings_counts = np.array(item_ratings_counts)
    
    stats = {
        "mean_ratings_per_item": float(np.mean(item_ratings_counts)),
        "median_ratings_per_item": float(np.median(item_ratings_counts)),
        "min_ratings_per_item": int(np.min(item_ratings_counts)),
        "max_ratings_per_item": int(np.max(item_ratings_counts)),
        "items_with_few_ratings": int(np.sum(item_ratings_counts < 5)),
    }
    
    logger.info(f"Item popularity stats: mean={stats['mean_ratings_per_item']:.1f} ratings/item")
    return stats


def preprocess_data(trainset: Any, testset: List) -> Dict[str, Any]:
    """
    Run all preprocessing steps and return comprehensive report.
    
    Args:
        trainset: Surprise trainset object
        testset: Test set as list of tuples
        
    Returns:
        Dictionary with all preprocessing results

    Raises:
        DataValidationError: If the training or test set is not usable
    """
    logger.info("Starting data preprocessing...")
    
    report = {
        "trainset_validation": validate_trainset(trainset),
        "testset_validation": validate_testset(testset),
        "rating_distribution": get_rating_distribution(trainset),
        "user_activity": get_user_activity_stats(trainset),
        "item_popularity": get_item_popularity_stats(trainset),
    }
    
    # Overall status
    report["preprocessing_successful"] = (
        report["trainset_validation"]["is_valid"] and 
        report["testset_validation"]["is_valid"]
    )
    
    if not report["preprocessing_successful"]:
        issues = report["trainset_validation"]["issues"] + report["testset_validation"]["issues"]
        raise DataValidationError("Preprocessing failed: " + "; ".join(issues))

    logger.info("Preprocessing completed")
    return report
