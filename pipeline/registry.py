"""
Model Registry Stage for ML Pipeline.

This module handles:
- Finding the best model from experiments
- Registering models to MLflow Model Registry
- Promoting a model version to champion

The starter code used the stages 'Staging' and 'Production'. MLflow has
deprecated them, so the version in use is marked with the alias 'champion'.
"""

import logging
import math
from typing import Any, Dict, List, Optional

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from pipeline.config import (
    CHAMPION_ALIAS,
    CV_FOLDS,
    MLFLOW_EXPERIMENT_NAME,
    RANDOM_STATE,
    REGISTERED_MODEL_NAME,
    TEST_SIZE,
)
from pipeline.evaluation import evaluate_model
from pipeline.exceptions import RegistryError
from pipeline.training import MODEL_PATH_IN_RUN, load_trained_model

logger = logging.getLogger(__name__)

# Smaller differences are rounding noise, for example between two processor types
MIN_IMPROVEMENT = 1e-6

# Runs can only be compared if they used the same data, split and folds
COMPARABLE_PARAMS = {
    "seed": str(RANDOM_STATE),
    "test_size": str(TEST_SIZE),
    "cv_folds": str(CV_FOLDS),
}


# =============================================================================
# Finding runs
# =============================================================================
def _search_valid_runs(
    experiment_name: str, metric: str, data_sha256: Optional[str] = None
) -> List[Any]:
    """Return finished and evaluated runs, newest first."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise RegistryError(f"Experiment '{experiment_name}' not found")

    conditions = ["attributes.status = 'FINISHED'"]
    conditions += [f"params.{name} = '{value}'" for name, value in COMPARABLE_PARAMS.items()]
    if data_sha256:
        conditions.append(f"tags.data_sha256 = '{data_sha256}'")

    runs, page_token = [], None
    while True:
        page = client.search_runs(
            [experiment.experiment_id],
            filter_string=" and ".join(conditions),
            order_by=["attributes.start_time DESC"],
            page_token=page_token,
        )
        runs.extend(page)
        page_token = page.token
        if not page_token:
            break

    return [
        run for run in runs
        if "data_sha256" in run.data.tags
        and all(math.isfinite(run.data.metrics.get(name, math.nan)) for name in (metric, "test_rmse"))
    ]


def _run_info(run: Any) -> Dict[str, Any]:
    return {
        "run_id": run.info.run_id,
        "metrics": run.data.metrics,
        "params": run.data.params,
        "tags": run.data.tags,
        "artifact_uri": run.info.artifact_uri,
    }


def find_best_run(
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    metric: str = "cv_rmse_mean",
    ascending: bool = True,
    data_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Find the best run from an experiment based on a metric.

    Only finished and evaluated runs on the same data are compared. Of equally
    good runs the oldest wins, so repeating a training does not change the result.

    Args:
        experiment_name: Name of the MLflow experiment
        metric: Metric to optimize (default: 'cv_rmse_mean')
        ascending: If True, lower is better (default: True for RMSE)
        data_sha256: Data the runs must have used. Defaults to that of the newest run

    Returns:
        Dictionary with run_id, metrics, params, tags and artifact_uri

    Raises:
        RegistryError: If there is no valid run
    """
    runs = _search_valid_runs(experiment_name, metric, data_sha256)
    if not runs:
        raise RegistryError(f"No valid runs found in experiment '{experiment_name}'")

    data_sha256 = data_sha256 or runs[0].data.tags["data_sha256"]
    sign = 1 if ascending else -1
    best = min(
        (run for run in runs if run.data.tags["data_sha256"] == data_sha256),
        key=lambda run: (round(sign * run.data.metrics[metric], 6), run.info.start_time),
    )
    return _run_info(best)


def compare_runs(
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    metric: str = "cv_rmse_mean",
    top_n: int = 5
) -> List[Dict[str, Any]]:
    """
    Get top N runs from an experiment.

    Args:
        experiment_name: Name of the experiment
        metric: Metric to sort by, lower is better
        top_n: Number of runs to return

    Returns:
        List of run information sorted by metric
    """
    runs = _search_valid_runs(experiment_name, metric)
    return [_run_info(run) for run in sorted(runs, key=lambda r: r.data.metrics[metric])[:top_n]]


# =============================================================================
# Registering and promoting
# =============================================================================
def register_model(run_id: str, model_name: str, artifact_path: str = MODEL_PATH_IN_RUN) -> str:
    """
    Register a model from an MLflow run to the Model Registry.

    A run is registered only once: if it already has a version, that one is returned.

    Args:
        run_id: MLflow run ID containing the model
        model_name: Name for the registered model
        artifact_path: Path to the model artifact within the run

    Returns:
        Version number of the registered model (as string)
    """
    for existing in MlflowClient().search_model_versions(f"name = '{model_name}'"):
        if existing.run_id == run_id:
            logger.info(f"Run {run_id} is already {model_name} version {existing.version}")
            return str(existing.version)

    result = mlflow.register_model(f"runs:/{run_id}/{artifact_path}", model_name)
    logger.info(f"Model registered: {model_name} version {result.version}")
    return str(result.version)


def transition_model_stage(model_name: str, version: str, stage: str = CHAMPION_ALIAS) -> None:
    """
    Give a model version an alias, taking it away from the version that had it.

    Args:
        model_name: Name of the registered model
        version: Version number to promote
        stage: Alias to set (the name comes from the starter code)
    """
    MlflowClient().set_registered_model_alias(model_name, stage, version)
    logger.info(f"Model {model_name} v{version} is now '{stage}'")


def get_production_model(
    model_name: str = REGISTERED_MODEL_NAME, stage: str = CHAMPION_ALIAS
) -> Optional[Dict[str, Any]]:
    """
    Get the model version currently in use.

    Args:
        model_name: Name of the registered model
        stage: Alias of the version in use

    Returns:
        Dictionary with name, version, stage and run_id, or None if there is none
    """
    client = MlflowClient()
    try:
        registered = client.get_registered_model(model_name)
    except MlflowException as e:
        if e.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise  # For example a server problem: must not look like "no champion"
    if stage not in registered.aliases:
        return None

    version = client.get_model_version_by_alias(model_name, stage)
    return {
        "name": model_name,
        "version": str(version.version),
        "stage": stage,
        "run_id": version.run_id,
    }


def _champion_rmse(champion: Dict[str, Any], best_run: Dict[str, Any], testset: Optional[List]) -> float:
    """Return the champion's RMSE on the test set that the new model was evaluated on."""
    client = MlflowClient()
    champion_run = _run_info(client.get_run(champion["run_id"]))

    same_data = champion_run["tags"].get("data_sha256") == best_run["tags"]["data_sha256"]
    same_split = all(
        champion_run["params"].get(name) == best_run["params"][name] for name in ("seed", "test_size")
    )
    if same_data and same_split:
        return champion_run["metrics"]["test_rmse"]

    if testset is None:
        raise RegistryError(
            "The data has changed since the champion was trained. "
            "Pass the new test set, so that the champion can be evaluated on it."
        )
    model = load_trained_model(champion["run_id"])
    rmse = evaluate_model(model, testset, champion["run_id"], log_to_mlflow=False)["rmse"]
    note = (
        f"RMSE {rmse:.6f} on the test set of data {best_run['tags']['data_sha256'][:12]}. "
        "This model may have been trained on some of these ratings, "
        "so its result can look better than it is."
    )
    logger.warning(f"Champion v{champion['version']} evaluated again: {note}")
    client.set_model_version_tag(champion["name"], champion["version"], "reevaluation", note)
    return rmse


def register_best_model(
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    model_name: str = REGISTERED_MODEL_NAME,
    metric: str = "cv_rmse_mean",
    stage: str = CHAMPION_ALIAS,
    data_sha256: Optional[str] = None,
    testset: Optional[List] = None,
) -> Dict[str, Any]:
    """
    Register the best model, and promote it if it beats the current champion.

    The best run is chosen by cross-validation. The test set only decides
    whether it replaces the champion.

    Args:
        experiment_name: Name of the MLflow experiment
        model_name: Name for the registered model
        metric: Metric to choose the best run by
        stage: Alias of the version in use
        data_sha256: Data the runs must have used. Defaults to that of the newest run
        testset: Current test set, needed when the data has changed since the
            champion was trained

    Returns:
        Dictionary with run_id, model_name, version, metrics, promoted (bool),
        reason, and stage (None if the version was not promoted)

    Raises:
        RegistryError: If there is no valid run, or the champion cannot be compared
    """
    best_run = find_best_run(experiment_name, metric, data_sha256=data_sha256)
    champion = get_production_model(model_name, stage)
    new_rmse = best_run["metrics"]["test_rmse"]

    if champion is None:
        promote, reason = True, "there was no champion"
    elif champion["run_id"] == best_run["run_id"]:
        promote, reason = False, "it is already the champion"
    else:
        old_rmse = _champion_rmse(champion, best_run, testset)
        promote = new_rmse < old_rmse - MIN_IMPROVEMENT
        reason = f"test RMSE {new_rmse:.6f}, champion v{champion['version']} {old_rmse:.6f}"

    version = register_model(best_run["run_id"], model_name)
    if promote:
        transition_model_stage(model_name, version, stage)
    logger.info(f"{model_name} v{version} {'promoted' if promote else 'not promoted'}: {reason}")

    is_champion = promote or (champion is not None and champion["run_id"] == best_run["run_id"])
    return {
        "run_id": best_run["run_id"],
        "model_name": model_name,
        "version": version,
        "stage": stage if is_champion else None,
        "metrics": best_run["metrics"],
        "promoted": promote,
        "reason": reason,
    }


def list_registered_models() -> List[Dict[str, Any]]:
    """
    List all registered models.

    Returns:
        List with the name, aliases and versions of each model
    """
    client = MlflowClient()
    return [
        {
            "name": model.name,
            "aliases": {alias: str(v) for alias, v in model.aliases.items()},
            "versions": [
                {"version": str(v.version), "run_id": v.run_id}
                for v in client.search_model_versions(f"name = '{model.name}'")
            ],
        }
        for model in client.search_registered_models()
    ]
