"""
Experiment Runner - Run multiple experiments for hyperparameter tuning.

This script runs multiple experiments with different configurations
and logs all results to MLflow for comparison.

TODO: Complete the functions marked with TODO.

Usage:
    python -m experiments.run_experiments
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import mlflow

from pipeline.config import EXPERIMENT_CONFIGS, MLFLOW_TRACKING_URI
from pipeline.data_ingestion import load_and_split
from pipeline.training import setup_mlflow, train_with_config
from pipeline.evaluation import evaluate_model
from pipeline.registry import compare_runs

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "hyperparameter-tuning"

# The report section between these markers is regenerated on every run
REPORT_START = "<!-- results:start -->"
REPORT_END = "<!-- results:end -->"


def describe_params(config: Dict[str, Any]) -> str:
    """Describe the hyperparameters of a config in one short line."""
    parts = []
    for key, value in config.items():
        if key == "sim_options":
            parts.append(f"sim={value['name']}")
            parts.append("user-based" if value.get("user_based", True) else "item-based")
        elif key not in ("model_type", "random_state"):
            parts.append(f"{key}={value}")
    return ", ".join(parts)


def make_run_name(config: Dict[str, Any]) -> str:
    """Build a readable run name, e.g. 'svd_n_factors=50_n_epochs=20'."""
    return f"{config['model_type']}_{describe_params(config).replace(', ', '_')}"


# =============================================================================
# TODO 1: Implement run_single_experiment function
# =============================================================================
def run_single_experiment(
    trainset: Any,
    testset: Any,
    config: Dict[str, Any],
    experiment_name: str = EXPERIMENT_NAME
) -> Dict[str, Any]:
    """
    Run a single experiment with the given configuration.
    
    TODO: Implement this function that:
    1. Sets the MLflow experiment
    2. Extracts model_type from config
    3. Trains the model using train_model()
    4. Evaluates the model using evaluate_model()
    5. Returns experiment results
    
    Args:
        trainset: Training data
        testset: Test data
        config: Configuration dictionary with model_type and hyperparameters
        experiment_name: Name of the MLflow experiment
        
    Returns:
        Dictionary with experiment results:
        {
            'config': dict,
            'run_id': str,
            'metrics': dict
        }
    """
    mlflow.set_experiment(experiment_name)

    model, run_id = train_with_config(
        trainset, {**config, "run_name": make_run_name(config)}
    )
    metrics = evaluate_model(model, testset, run_id)

    return {"config": config, "run_id": run_id, "metrics": metrics}


# =============================================================================
# TODO 2: Implement run_all_experiments function
# =============================================================================
def run_all_experiments(
    configs: List[Dict[str, Any]] = EXPERIMENT_CONFIGS,
    experiment_name: str = EXPERIMENT_NAME
) -> List[Dict[str, Any]]:
    """
    Run all experiments defined in configs.
    
    TODO: Implement this function that:
    1. Loads data once (for efficiency)
    2. Iterates through all configs
    3. Runs each experiment using run_single_experiment()
    4. Collects and returns all results
    
    Args:
        configs: List of configuration dictionaries
        experiment_name: Name of the MLflow experiment
        
    Returns:
        List of experiment results
    """
    logger.info(f"Running {len(configs)} experiments...")
    trainset, testset, _ = load_and_split()

    results = []
    for i, config in enumerate(configs, 1):
        logger.info(f"Experiment {i}/{len(configs)}: {config}")
        try:
            results.append(
                run_single_experiment(trainset, testset, config, experiment_name)
            )
        except Exception as e:
            # One bad configuration must not stop the others
            logger.exception(f"Experiment {i} failed")
            results.append({"config": config, "error": str(e)})

    return results


# =============================================================================
# TODO 3: Implement generate_experiment_report function
# =============================================================================
def generate_experiment_report(
    results: List[Dict[str, Any]],
    output_path: str = "experiment_report.md"
) -> str:
    """
    Generate a markdown report from experiment results.
    
    TODO: Implement this function that creates a markdown report with:
    1. Summary statistics
    2. Table of all experiments with metrics
    3. Best performing model details
    4. Recommendations
    
    Args:
        results: List of experiment results
        output_path: Path to save the report
        
    Returns:
        Report content as string
    """
    successful = sorted(
        (r for r in results if "metrics" in r), key=lambda r: r["metrics"]["rmse"]
    )
    failed = [r for r in results if "error" in r]

    lines = [
        REPORT_START,
        f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "### Summary",
        "",
        f"- Total experiments: {len(results)}",
        f"- Successful: {len(successful)}",
        f"- Failed: {len(failed)}",
        "",
        "### Results (best RMSE first)",
        "",
        "| # | Model | Parameters | RMSE | MAE | MAPE (%) | Coverage (%) |",
        "|---|-------|------------|------|-----|----------|--------------|",
    ]
    for i, r in enumerate(successful, 1):
        m = r["metrics"]
        lines.append(
            f"| {i} | {r['config']['model_type']} | {describe_params(r['config'])} "
            f"| {m['rmse']:.4f} | {m['mae']:.4f} | {m.get('mape', float('nan')):.2f} "
            f"| {m['coverage']:.2f} |"
        )

    if successful:
        best = successful[0]
        lines += [
            "",
            "### Best model",
            "",
            f"- Model: {best['config']['model_type']} ({describe_params(best['config'])})",
            f"- RMSE: {best['metrics']['rmse']:.4f}",
            f"- MAE: {best['metrics']['mae']:.4f}",
            f"- Run ID: `{best['run_id']}`",
        ]
    if failed:
        lines += ["", "### Failed experiments", ""]
        lines += [f"- {r['config']}: {r['error']}" for r in failed]
    lines.append(REPORT_END)
    section = "\n".join(lines)

    # Replace only the generated section, keep the analysis written by hand
    path = Path(output_path)
    content = path.read_text(encoding="utf-8") if path.exists() else ""
    if REPORT_START in content and REPORT_END in content:
        before, rest = content.split(REPORT_START, 1)
        content = before + section + rest.split(REPORT_END, 1)[1]
    else:
        content = f"# Experiment Report\n\n{section}\n\n{content}"
    path.write_text(content, encoding="utf-8")

    return content


# =============================================================================
# Main Execution
# =============================================================================
def main():
    """Run all experiments and generate report."""
    
    logger.info("=" * 60)
    logger.info("Starting Experiment Runner")
    logger.info("=" * 60)
    
    # Setup MLflow
    setup_mlflow()
    
    # Run experiments
    results = run_all_experiments(EXPERIMENT_CONFIGS, EXPERIMENT_NAME)
    
    # Generate report
    generate_experiment_report(results, "experiment_report.md")
    
    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("Experiment Summary")
    logger.info("=" * 60)
    
    successful = [r for r in results if 'metrics' in r]
    if successful:
        best = min(successful, key=lambda x: x['metrics'].get('rmse', float('inf')))
        logger.info(f"Total experiments: {len(results)}")
        logger.info(f"Successful: {len(successful)}")
        logger.info(f"Best RMSE: {best['metrics']['rmse']:.4f}")
        logger.info(f"Best config: {best['config']}")
    
    # Compare top runs
    logger.info("\nTop 5 runs:")
    top_runs = compare_runs(EXPERIMENT_NAME, metric="rmse", top_n=5)
    for i, run in enumerate(top_runs, 1):
        logger.info(f"  {i}. RMSE={run['metrics'].get('rmse', float('nan')):.4f} - {run['params']}")
    
    logger.info("\nReport saved to: experiment_report.md")
    logger.info(f"View experiments in MLflow UI: {MLFLOW_TRACKING_URI}")
    
    return results


if __name__ == "__main__":
    main()
