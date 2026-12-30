"""
Experiment Runner - Run multiple experiments for hyperparameter tuning.

This script runs every configuration in EXPERIMENT_CONFIGS, logs the results to
MLflow, and exports them from MLflow to reports/ for the experiment report.

Usage:
    python -m experiments.run_experiments
    python -m experiments.run_experiments --export-only
"""

import argparse
import logging
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Union

import mlflow
import pandas as pd

from pipeline.config import (
    ARTIFACTS_DIR,
    EXPERIMENT_CONFIGS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    REPORTS_DIR,
)
from pipeline.data_ingestion import load_and_split
from pipeline.evaluation import evaluate_model
from pipeline.logs import configure_logging
from pipeline.registry import compare_runs
from pipeline.training import flatten_params, setup_mlflow, train_with_config

logger = logging.getLogger(__name__)

RUN_SOURCE = "experiments"
EXPORT_METRICS = [
    "cv_rmse_mean", "cv_rmse_std", "cv_mae_mean", "cv_mae_std",
    "test_rmse", "test_mae", "test_coverage", "fit_time_seconds", "model_size_mb",
]


def get_run_name(config: Dict[str, Any]) -> str:
    """Describe a configuration, for example 'svd n_factors=50 n_epochs=20'."""
    params = {name: value for name, value in config.items() if name != "model_type"}
    parts = [f"{name.split('.')[-1]}={value}" for name, value in flatten_params(params).items()]
    return " ".join([config["model_type"], *parts])


def run_single_experiment(
    trainset: Any,
    testset: Any,
    config: Dict[str, Any],
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    data_sha256: str = "unknown",
) -> Dict[str, Any]:
    """
    Run a single experiment with the given configuration.

    Args:
        trainset: Training data
        testset: Test data
        config: Configuration dictionary with model_type and hyperparameters
        experiment_name: Name of the MLflow experiment
        data_sha256: SHA-256 of the raw data, stored as a run tag

    Returns:
        Dictionary with config, run_id and metrics. The metrics are those of the
        MLflow run: cv_rmse_mean, test_rmse and so on
    """
    mlflow.set_experiment(experiment_name)
    model, run_id = train_with_config(
        trainset,
        config,
        run_name=get_run_name(config),
        tags={"data_sha256": data_sha256, "run_source": RUN_SOURCE},
    )
    evaluate_model(model, testset, run_id)
    return {"config": config, "run_id": run_id, "metrics": mlflow.get_run(run_id).data.metrics}


def run_all_experiments(
    configs: List[Dict[str, Any]] = EXPERIMENT_CONFIGS,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME
) -> List[Dict[str, Any]]:
    """
    Run all experiments defined in configs, on the same split and the same folds.

    A failed experiment is recorded, and the remaining ones still run.

    Args:
        configs: List of configuration dictionaries
        experiment_name: Name of the MLflow experiment

    Returns:
        List of experiment results; failed ones have 'error' instead of 'metrics'
    """
    trainset, testset, stats = load_and_split()

    results = []
    for number, config in enumerate(configs, 1):
        logger.info(f"Experiment {number}/{len(configs)}: {get_run_name(config)}")
        try:
            results.append(run_single_experiment(
                trainset, testset, config, experiment_name, stats["data_sha256"]
            ))
        except Exception as e:
            logger.exception("Experiment failed")
            results.append({"config": config, "error": f"{type(e).__name__}: {e}"})
    return results


def generate_experiment_report(
    results: List[Dict[str, Any]],
    output_path: Union[str, Path] = ARTIFACTS_DIR / "experiment_summary.md"
) -> str:
    """
    Generate a short markdown summary of the results, best model first.

    The analysis is in reports/EXPERIMENT_REPORT.md, which is written by hand.

    Args:
        results: List of experiment results
        output_path: Path to save the summary

    Returns:
        Summary as string
    """
    successful = sorted(
        (r for r in results if "metrics" in r), key=lambda r: r["metrics"]["cv_rmse_mean"]
    )
    failed = [r for r in results if "error" in r]

    lines = [
        "# Experiment Summary",
        "",
        f"{len(results)} experiments, {len(successful)} successful, {len(failed)} failed.",
        "",
        "| Experiment | CV RMSE | CV std | CV MAE | Test RMSE | Test MAE | Fit time (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for result in successful:
        m = result["metrics"]
        lines.append(
            f"| {get_run_name(result['config'])} | {m['cv_rmse_mean']:.4f} | {m['cv_rmse_std']:.4f} "
            f"| {m['cv_mae_mean']:.4f} | {m['test_rmse']:.4f} | {m['test_mae']:.4f} "
            f"| {m['fit_time_seconds']:.2f} |"
        )
    if failed:
        lines += ["", "## Failed", ""]
        lines += [f"- {get_run_name(r['config'])}: {r['error']}" for r in failed]

    content = "\n".join(lines) + "\n"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content)
    return content


def export_experiments(
    output_dir: Union[str, Path] = REPORTS_DIR, experiment_name: str = MLFLOW_EXPERIMENT_NAME
) -> pd.DataFrame:
    """
    Export the experiments from MLflow to experiments.csv and fold_metrics.csv.

    If an experiment was run several times, its newest finished run is used.

    Args:
        output_dir: Folder to write to
        experiment_name: Name of the MLflow experiment

    Returns:
        The table written to experiments.csv, best model first
    """
    runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        filter_string=f"tags.run_source = '{RUN_SOURCE}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    )
    if runs.empty:
        raise ValueError(f"No finished experiments found in '{experiment_name}'")
    runs = runs.drop_duplicates("tags.mlflow.runName")

    table = pd.DataFrame({
        "run_name": runs["tags.mlflow.runName"],
        "model_type": runs["params.model_type"],
        **{name: runs[f"metrics.{name}"] for name in EXPORT_METRICS},
        **{
            column[len("params."):]: runs[column]
            for column in sorted(runs.columns)
            if column.startswith("params.") and column != "params.model_type"
        },
        "run_id": runs["run_id"],
        "data_sha256": runs["tags.data_sha256"],
        "git_commit": runs["tags.git_commit"],
    }).sort_values("cv_rmse_mean")

    folds = []
    with tempfile.TemporaryDirectory() as folder:
        for row in table.itertuples():
            path = mlflow.artifacts.download_artifacts(
                run_id=row.run_id,
                artifact_path="cv_results/fold_metrics.csv",
                dst_path=str(Path(folder) / row.run_id),
            )
            folds.append(pd.read_csv(path).assign(run_name=row.run_name))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "experiments.csv", index=False)
    pd.concat(folds)[["run_name", "fold", "rmse", "mae"]].to_csv(
        output_dir / "fold_metrics.csv", index=False
    )
    return table


def main() -> int:
    """Run all experiments and export the results. Returns the exit code."""
    parser = argparse.ArgumentParser(description="Run the hyperparameter experiments")
    parser.add_argument(
        "--export-only", action="store_true", help="Only export existing results from MLflow"
    )
    args = parser.parse_args()
    configure_logging()

    setup_mlflow()
    failed = 0
    if not args.export_only:
        results = run_all_experiments()
        failed = sum("error" in result for result in results)
        print("\n" + generate_experiment_report(results))

        print("Best runs in MLflow:")
        for position, run in enumerate(compare_runs(top_n=5), 1):
            name = run["tags"].get("mlflow.runName")
            print(f"  {position}. CV RMSE={run['metrics']['cv_rmse_mean']:.4f}  {name}")

    if args.export_only or failed < len(results):
        table = export_experiments()
        print(f"\nExported {len(table)} experiments to {REPORTS_DIR}")
    print(f"MLflow: {MLFLOW_TRACKING_URI}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
