"""
Model Evaluation Stage for ML Pipeline.

This module handles:
- Making predictions on test data
- Calculating evaluation metrics
- Logging metrics to MLflow
- Creating evaluation visualizations

The test set is used for reporting and for the promotion check in registry.py.
Models are chosen by cross-validation, never by these metrics.
"""

import logging
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")  # No display in containers and scheduled tasks

import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
from surprise import accuracy  # noqa: E402

logger = logging.getLogger(__name__)


def evaluate_model(
    model: Any,
    testset: List,
    run_id: str,
    log_to_mlflow: bool = True
) -> Dict[str, float]:
    """
    Evaluate model and log metrics to MLflow.

    Args:
        model: Trained Surprise model
        testset: Test set as list of (user, item, rating) tuples
        run_id: MLflow run ID to log metrics to
        log_to_mlflow: Whether to log metrics to MLflow

    Returns:
        Dictionary with 'rmse', 'mae' and the values of calculate_additional_metrics().
        In MLflow the names start with 'test_', to tell them from the CV metrics.

    Raises:
        ValueError: If the test set is empty

    Example:
        metrics = evaluate_model(model, testset, run_id)
        print(f"RMSE: {metrics['rmse']:.4f}")
    """
    if not testset:
        raise ValueError("The test set is empty")

    logger.info("Evaluating model...")
    predictions = model.test(testset)
    metrics = {
        "rmse": float(accuracy.rmse(predictions, verbose=False)),
        "mae": float(accuracy.mae(predictions, verbose=False)),
        **calculate_additional_metrics(predictions),
    }

    if log_to_mlflow:
        # Resumes the training run; an error in this block marks it as FAILED
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics({f"test_{name}": value for name, value in metrics.items()})
            for name, create_plot in (
                ("prediction_distribution", create_prediction_distribution_plot),
                ("error_by_rating", create_error_by_rating_plot),
            ):
                figure = create_plot(predictions)
                mlflow.log_figure(figure, f"plots/{name}.png")
                plt.close(figure)

    logger.info(f"Evaluation complete. RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}")
    return metrics


def calculate_additional_metrics(predictions: List) -> Dict[str, float]:
    """
    Calculate additional evaluation metrics beyond RMSE and MAE.

    Args:
        predictions: List of Surprise Prediction objects

    Returns:
        Dictionary with:
        - mse: mean squared error
        - mape: mean absolute percentage error (ratings are never 0)
        - coverage: share of pairs the model could predict itself, in percent.
          For the others Surprise falls back to the global mean
    """
    actual = np.array([pred.r_ui for pred in predictions])
    estimated = np.array([pred.est for pred in predictions])
    impossible = [bool(pred.details.get("was_impossible")) for pred in predictions]

    return {
        "mse": float(np.mean((actual - estimated) ** 2)),
        "mape": float(np.mean(np.abs(actual - estimated) / actual) * 100),
        "coverage": float(100 * (1 - np.mean(impossible))),
    }


# =============================================================================
# Visualization Functions
# =============================================================================
def create_prediction_distribution_plot(predictions: List) -> plt.Figure:
    """
    Create a plot showing prediction vs actual rating distribution.
    
    Args:
        predictions: List of Surprise Prediction objects
        
    Returns:
        Matplotlib figure
    """
    actuals = [pred.r_ui for pred in predictions]
    estimated = [pred.est for pred in predictions]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Plot 1: Scatter plot of actual vs predicted
    axes[0].scatter(actuals, estimated, alpha=0.1, s=1)
    axes[0].plot([1, 5], [1, 5], 'r--', label='Perfect prediction')
    axes[0].set_xlabel('Actual Rating')
    axes[0].set_ylabel('Predicted Rating')
    axes[0].set_title('Actual vs Predicted Ratings')
    axes[0].legend()
    
    # Plot 2: Distribution of actual ratings
    axes[1].hist(actuals, bins=20, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Rating')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Distribution of Actual Ratings')
    
    # Plot 3: Distribution of prediction errors
    errors = np.array(estimated) - np.array(actuals)
    axes[2].hist(errors, bins=50, edgecolor='black', alpha=0.7)
    axes[2].axvline(x=0, color='r', linestyle='--')
    axes[2].set_xlabel('Prediction Error')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title('Distribution of Prediction Errors')
    
    plt.tight_layout()
    return fig


def create_error_by_rating_plot(predictions: List) -> plt.Figure:
    """
    Create a plot showing error distribution by actual rating.
    
    Args:
        predictions: List of Surprise Prediction objects
        
    Returns:
        Matplotlib figure
    """
    # Group predictions by actual rating
    rating_groups = {}
    for pred in predictions:
        rating = round(pred.r_ui)
        if rating not in rating_groups:
            rating_groups[rating] = []
        rating_groups[rating].append(pred.est - pred.r_ui)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ratings = sorted(rating_groups.keys())
    positions = range(len(ratings))
    
    bp = ax.boxplot(
        [rating_groups[r] for r in ratings],
        positions=positions,
        widths=0.6
    )
    
    ax.set_xticklabels([str(r) for r in ratings])
    ax.set_xlabel('Actual Rating')
    ax.set_ylabel('Prediction Error')
    ax.set_title('Prediction Error by Actual Rating')
    ax.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    
    return fig
