"""
Pipeline Runner - Orchestrates all pipeline stages.

This script runs the complete ML pipeline without Airflow:
1. Data ingestion
2. Data validation
3. Preprocessing
4. Training (with MLflow tracking)
5. Evaluation
6. Model registration (optional)

Usage:
    python -m pipeline.run_pipeline
    python -m pipeline.run_pipeline --model-type svd --n-factors 100
    python -m pipeline.run_pipeline --model-type all --register
"""

import argparse
import logging
import sys
import tempfile
from typing import Any, Dict, Optional

from pipeline.config import DEFAULT_MODEL_TYPE, PIPELINE_MODEL_TYPES
from pipeline.data_ingestion import compute_sha256, ingest_ratings, load_ratings
from pipeline.evaluation import evaluate_model
from pipeline.logs import configure_logging
from pipeline.preprocessing import load_split, preprocess_data, save_split
from pipeline.registry import register_best_model
from pipeline.training import get_default_params, list_available_models, setup_mlflow, train_model
from pipeline.validation import validate_ratings

logger = logging.getLogger(__name__)

ALL_MODELS = "all"


def run_pipeline(
    model_type: str = DEFAULT_MODEL_TYPE,
    register: bool = False,
    ratings_path: Optional[str] = None,
    **model_params
) -> Dict[str, Any]:
    """
    Run the complete ML pipeline. Any failing stage stops it with an exception.

    Args:
        model_type: Type of model to train, or 'all' for the models of the weekly DAG
        register: Whether to register the best model after training
        ratings_path: Rating file to use instead of MovieLens 100K
        **model_params: Hyperparameters that replace those in MODEL_CONFIGS

    Returns:
        Dictionary with data_stats, models (run_id and metrics per model type)
        and registration
    """
    if model_type == ALL_MODELS and model_params:
        raise ValueError("Hyperparameters can only be set for a single model type")
    model_types = PIPELINE_MODEL_TYPES if model_type == ALL_MODELS else [model_type]

    setup_mlflow()
    with tempfile.TemporaryDirectory() as run_dir:
        logger.info("[1/6] Ingesting data")
        raw_path = ingest_ratings(ratings_path, run_dir)
        data_sha256 = compute_sha256(raw_path)

        logger.info("[2/6] Validating data")
        ratings = load_ratings(raw_path)
        data_stats = validate_ratings(ratings)

        logger.info("[3/6] Preprocessing data")
        trainset, testset = load_split(save_split(ratings, run_dir))
        preprocess_data(trainset, testset)

    results: Dict[str, Any] = {"data_stats": data_stats, "models": {}, "registration": None}
    for name in model_types:
        logger.info("[4/6] Training %s", name)
        model, run_id = train_model(
            trainset,
            model_type=name,
            run_name=f"pipeline_{name}",
            tags={"data_sha256": data_sha256, "run_source": "manual"},
            **{**get_default_params(name), **model_params},
        )
        logger.info("[5/6] Evaluating %s", name)
        metrics = evaluate_model(model, testset, run_id)
        results["models"][name] = {"run_id": run_id, "metrics": metrics}

    if register:
        logger.info("[6/6] Registering the best model")
        results["registration"] = register_best_model(data_sha256=data_sha256, testset=testset)

    return results


def main() -> int:
    """Main entry point with CLI arguments. Returns the exit code."""
    parser = argparse.ArgumentParser(
        description="Run the ML Pipeline for Movie Rating Prediction"
    )
    parser.add_argument(
        "--model-type",
        default=DEFAULT_MODEL_TYPE,
        choices=[*list_available_models(), ALL_MODELS],
        help="Type of model to train, or 'all' for the models of the weekly DAG",
    )
    parser.add_argument("--n-factors", type=int, help="Number of factors (for SVD/NMF)")
    parser.add_argument("--n-epochs", type=int, help="Number of training epochs (for SVD/NMF)")
    parser.add_argument("--ratings-path", help="Rating file to use instead of MovieLens 100K")
    parser.add_argument(
        "--register", action="store_true", help="Register the best model after training"
    )
    args = parser.parse_args()
    configure_logging()

    model_params = {
        name: getattr(args, name)
        for name in ("n_factors", "n_epochs")
        if getattr(args, name) is not None
    }
    try:
        results = run_pipeline(args.model_type, args.register, args.ratings_path, **model_params)
    except Exception:
        logger.exception("Pipeline failed")
        return 1

    for name, result in results["models"].items():
        metrics = result["metrics"]
        print(f"{name}: test RMSE={metrics['rmse']:.6f} MAE={metrics['mae']:.6f} run={result['run_id']}")
    if results["registration"]:
        info = results["registration"]
        print(f"Registered {info['model_name']} v{info['version']}, promoted: {info['promoted']} ({info['reason']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
