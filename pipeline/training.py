"""
Model Training Stage for ML Pipeline.

This module handles:
- Model initialization
- Cross-validation and training
- MLflow experiment tracking
"""

import inspect
import logging
import pickle
import subprocess
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from surprise import NMF, SVD, BaselineOnly, KNNBasic
from surprise.model_selection import KFold, cross_validate

from pipeline.config import (
    BASE_DIR,
    CV_FOLDS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_CONFIGS,
    RANDOM_STATE,
    TEST_SIZE,
)
from pipeline.data_ingestion import build_dataset
from pipeline.pyfunc_model import MODEL_ARTIFACT, SurpriseRatingModel

logger = logging.getLogger(__name__)

# =============================================================================
# Model Classes Registry
# =============================================================================
MODEL_CLASSES = {
    "svd": SVD,
    "nmf": NMF,
    "knn": KNNBasic,
    "baseline": BaselineOnly,
}

# Defaults that Surprise applies inside nested options, where they cannot be
# read from the constructor. They are filled in so that MLflow shows them too.
NESTED_DEFAULTS = {
    "knn": {"sim_options": {"name": "msd", "user_based": True, "min_support": 1}},
    "baseline": {"bsl_options": {"method": "als", "n_epochs": 10, "reg_u": 15, "reg_i": 10}},
}

# Arguments that do not change the model
IGNORED_ARGUMENTS = {"self", "verbose", "kwargs"}

# Folder of the MLflow model inside each run
MODEL_PATH_IN_RUN = "model"
MODEL_REQUIREMENTS = ["numpy", "pandas", "scipy", "scikit-surprise", "mlflow"]


def setup_mlflow(
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME
) -> None:
    """
    Setup MLflow tracking.

    Args:
        tracking_uri: MLflow tracking server URI
        experiment_name: Name of the experiment
    """
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(experiment_name)
    # If parallel tasks create the experiment at the same time, the call above
    # returns it without activating it, and runs would go to "Default". Selecting
    # it by ID always activates it.
    mlflow.set_experiment(experiment_id=experiment.experiment_id)
    logger.info(f"MLflow configured: URI={tracking_uri}, Experiment={experiment_name}")


# =============================================================================
# Parameters
# =============================================================================
def get_model_class(model_type: str):
    """
    Get the model class for a given model type.

    Args:
        model_type: Type of model ('svd', 'nmf', 'knn', 'baseline')

    Returns:
        Model class from Surprise library

    Raises:
        ValueError: If model_type is not supported
    """
    if model_type not in MODEL_CLASSES:
        raise ValueError(
            f"Unknown model type: {model_type}. Supported types: {list(MODEL_CLASSES)}"
        )
    return MODEL_CLASSES[model_type]


def resolve_params(model_type: str, model_params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Combine the given hyperparameters with the defaults of Surprise.

    Args:
        model_type: Type of model
        model_params: Hyperparameters that differ from the defaults

    Returns:
        Every hyperparameter of the model, including the random seed

    Raises:
        ValueError: If the model type or a hyperparameter does not exist.
            KNN models would otherwise silently ignore an unknown name.
    """
    arguments = inspect.signature(get_model_class(model_type).__init__).parameters
    params = {
        name: argument.default
        for name, argument in arguments.items()
        if name not in IGNORED_ARGUMENTS
    }
    unknown = set(model_params) - set(params)
    if unknown:
        raise ValueError(f"Unknown {model_type} hyperparameters: {sorted(unknown)}")

    if "random_state" in params:
        params["random_state"] = RANDOM_STATE
    params.update(model_params)
    for name, defaults in NESTED_DEFAULTS.get(model_type, {}).items():
        params[name] = {**defaults, **(params[name] or {})}
    return params


def flatten_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Turn {'sim_options': {'name': 'msd'}} into {'sim_options.name': 'msd'}."""
    flat = {}
    for name, value in params.items():
        if isinstance(value, dict):
            flat.update({f"{name}.{key}": item for key, item in value.items()})
        else:
            flat[name] = value
    return flat


def get_git_commit() -> str:
    """
    Return the current git commit, or 'unknown'.

    The files are read directly as a fallback, because the Airflow image has no git.
    """
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=BASE_DIR, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass

    git_dir = BASE_DIR / ".git"
    try:
        head = (git_dir / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[len("ref: "):]
        if (git_dir / ref).exists():
            return (git_dir / ref).read_text().strip()
        for line in (git_dir / "packed-refs").read_text().splitlines():
            if line.endswith(f" {ref}"):
                return line.split()[0]
    except OSError:
        pass
    return "unknown"


# =============================================================================
# Training
# =============================================================================
def cross_validate_model(trainset: Any, model_type: str, params: Dict[str, Any]) -> pd.DataFrame:
    """
    Run k-fold cross-validation on the training set only.

    The folds depend only on the training data and the seed, so every model is
    measured on the same folds and results can be compared fold by fold.

    Returns:
        Table with one row per fold: fold, rmse, mae, fit_time_seconds
    """
    ratings = pd.DataFrame(trainset.build_testset(), columns=["user_id", "movie_id", "rating"])
    results = cross_validate(
        get_model_class(model_type)(**params, verbose=False),
        build_dataset(ratings),
        measures=["RMSE", "MAE"],
        cv=KFold(n_splits=CV_FOLDS, random_state=RANDOM_STATE),
    )
    return pd.DataFrame({
        "fold": range(1, CV_FOLDS + 1),
        "rmse": results["test_rmse"],
        "mae": results["test_mae"],
        "fit_time_seconds": results["fit_time"],
    })


def _log_model(model: Any, folder: Path) -> None:
    """Save the trained model to the active run as an MLflow model."""
    model_file = folder / "model.pkl"
    with open(model_file, "wb") as f:
        pickle.dump(model, f)
    mlflow.log_metric("model_size_mb", model_file.stat().st_size / 1024**2)

    trainset = model.trainset
    example = pd.DataFrame({
        "user_id": [trainset.to_raw_uid(0)], "movie_id": [trainset.to_raw_iid(0)]
    })
    prediction = pd.Series([3.5], name="predicted_rating")  # Only its type is used
    mlflow.pyfunc.log_model(
        artifact_path=MODEL_PATH_IN_RUN,
        python_model=SurpriseRatingModel(),
        artifacts={MODEL_ARTIFACT: str(model_file)},
        code_paths=[str(Path(__file__).resolve().parent)],
        signature=infer_signature(example, prediction),
        input_example=example,
        pip_requirements=[f"{name}=={version(name)}" for name in MODEL_REQUIREMENTS],
    )


def train_model(
    trainset: Any,
    model_type: str = "svd",
    run_name: Optional[str] = None,
    tags: Optional[Dict[str, str]] = None,
    **model_params
) -> Tuple[Any, str]:
    """
    Cross-validate and train a recommendation model, and log it to MLflow.

    An error ends the MLflow run with status FAILED and is raised again.

    Args:
        trainset: Surprise trainset object
        model_type: Type of model ('svd', 'nmf', 'knn', 'baseline')
        run_name: Optional name for the MLflow run
        tags: Optional run tags. 'data_sha256' is needed to register the model
        **model_params: Model hyperparameters

    Returns:
        Tuple of (trained_model, run_id)

    Example:
        model, run_id = train_model(
            trainset,
            model_type='svd',
            n_factors=100,
            n_epochs=20
        )
    """
    run_tags = {"git_commit": get_git_commit(), "run_source": "manual", **(tags or {})}

    with mlflow.start_run(run_name=run_name, tags=run_tags) as run:
        params = resolve_params(model_type, model_params)
        mlflow.log_params({
            "model_type": model_type,
            "seed": RANDOM_STATE,
            "cv_folds": CV_FOLDS,
            "test_size": TEST_SIZE,
            **flatten_params(params),
        })

        logger.info(f"Training {model_type} model...")
        folds = cross_validate_model(trainset, model_type, params)

        model = get_model_class(model_type)(**params, verbose=False)
        started = time.perf_counter()
        model.fit(trainset)
        fit_time = time.perf_counter() - started

        mlflow.log_metrics({
            "cv_rmse_mean": folds["rmse"].mean(),
            "cv_rmse_std": folds["rmse"].std(ddof=0),
            "cv_mae_mean": folds["mae"].mean(),
            "cv_mae_std": folds["mae"].std(ddof=0),
            "fit_time_seconds": fit_time,
        })
        with tempfile.TemporaryDirectory() as folder:
            fold_file = Path(folder) / "fold_metrics.csv"
            folds.to_csv(fold_file, index=False)
            mlflow.log_artifact(str(fold_file), "cv_results")
            _log_model(model, Path(folder))

        logger.info(
            f"Training complete. Run ID: {run.info.run_id}, CV RMSE={folds['rmse'].mean():.4f}"
        )
        return model, run.info.run_id


def train_with_config(
    trainset: Any, config: Dict[str, Any], **kwargs
) -> Tuple[Any, str]:
    """
    Train model using a configuration dictionary.

    Args:
        trainset: Surprise trainset object
        config: Configuration dictionary with model_type and hyperparameters
        **kwargs: run_name and tags, passed on to train_model()

    Returns:
        Tuple of (trained_model, run_id)

    Example:
        config = {"model_type": "svd", "n_factors": 100, "n_epochs": 20}
        model, run_id = train_with_config(trainset, config)
    """
    params = dict(config)
    model_type = params.pop("model_type")
    return train_model(trainset, model_type=model_type, **kwargs, **params)


def load_trained_model(run_id: str) -> Any:
    """Load the Surprise model that train_model() saved in an MLflow run."""
    model = mlflow.pyfunc.load_model(f"runs:/{run_id}/{MODEL_PATH_IN_RUN}")
    return model.unwrap_python_model().model


# =============================================================================
# Helper functions
# =============================================================================
def get_default_params(model_type: str) -> Dict[str, Any]:
    """
    Get default parameters for a model type.

    Args:
        model_type: Type of model

    Returns:
        Dictionary of default parameters
    """
    return dict(MODEL_CONFIGS.get(model_type, {}))


def list_available_models() -> List[str]:
    """
    List all available model types.

    Returns:
        List of model type names
    """
    return list(MODEL_CLASSES.keys())
