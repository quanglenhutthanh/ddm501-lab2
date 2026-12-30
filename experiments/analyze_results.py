"""
Create the charts and the fold-by-fold comparison of the experiment report.

Reads the files exported by run_experiments.py, so it needs no MLflow server.

Usage:
    python -m experiments.analyze_results
"""

from pathlib import Path
from typing import Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from pipeline.config import REPORTS_DIR  # noqa: E402

# Colors that stay distinguishable with color blindness
COLORS = {"svd": "#0072B2", "nmf": "#D55E00", "knn": "#009E73", "baseline": "#666666"}


def compare_folds(folds: pd.DataFrame, reference: str) -> pd.DataFrame:
    """
    Compare every experiment with a reference experiment, fold by fold.

    All experiments use the same folds, so the difference inside each fold shows
    the effect of the model without the effect of the fold being easy or hard.

    Args:
        folds: Table with run_name, fold and rmse
        reference: Name of the experiment to compare with

    Returns:
        Table with the mean and standard deviation of the RMSE difference
        (positive: worse than the reference), the number of folds in which the
        experiment was worse, and the p-value of a paired t-test
    """
    table = folds.pivot(index="fold", columns="run_name", values="rmse")
    rows = []
    for name in table.columns.drop(reference):
        difference = table[name] - table[reference]
        rows.append({
            "run_name": name,
            "reference": reference,
            "mean_difference": difference.mean(),
            "std_difference": difference.std(ddof=1),
            "folds_worse": int((difference > 0).sum()),
            "folds": len(difference),
            "p_value": stats.ttest_rel(table[name], table[reference]).pvalue,
        })
    return pd.DataFrame(rows).sort_values("mean_difference")


def plot_rmse(runs: pd.DataFrame, path: Path) -> None:
    """Chart of the CV RMSE of all experiments, with the spread between folds."""
    runs = runs.sort_values("cv_rmse_mean", ascending=False)
    figure, axis = plt.subplots(figsize=(10, 5.5))
    for position, run in enumerate(runs.itertuples()):
        axis.errorbar(
            run.cv_rmse_mean, position, xerr=run.cv_rmse_std,
            fmt="o", color=COLORS[run.model_type], capsize=3,
        )
    baseline = runs.loc[runs["model_type"] == "baseline", "cv_rmse_mean"]
    if not baseline.empty:
        axis.axvline(baseline.iloc[0], color=COLORS["baseline"], linestyle="--", linewidth=1)
    axis.set_yticks(range(len(runs)), runs["run_name"])
    axis.set_xlabel("RMSE, mean of 5 folds ± standard deviation (lower is better)")
    axis.set_title("Cross-validation RMSE; dashed line: baseline")
    axis.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_tradeoff(runs: pd.DataFrame, path: Path) -> None:
    """Chart of the error against training time and model size."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for axis, column, label in (
        (axes[0], "fit_time_seconds", "Training time in seconds (log scale)"),
        (axes[1], "model_size_mb", "Model size in MB (log scale)"),
    ):
        for model_type, group in runs.groupby("model_type"):
            axis.scatter(group[column], group["cv_rmse_mean"],
                         color=COLORS[model_type], label=model_type, s=45)
        axis.set_xscale("log")
        axis.set_xlabel(label)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("CV RMSE (lower is better)")
    axes[1].legend(title="Model")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def analyze(reports_dir: Union[str, Path] = REPORTS_DIR) -> pd.DataFrame:
    """Write the charts and fold_comparison.csv, and return the comparison."""
    reports_dir = Path(reports_dir)
    runs = pd.read_csv(reports_dir / "experiments.csv")
    folds = pd.read_csv(reports_dir / "fold_metrics.csv")

    figures = reports_dir / "figures"
    figures.mkdir(exist_ok=True)
    plot_rmse(runs, figures / "cv_rmse.png")
    plot_tradeoff(runs, figures / "tradeoff.png")

    ranking = runs.sort_values("cv_rmse_mean")["run_name"].tolist()
    baseline = runs.loc[runs["model_type"] == "baseline", "run_name"]
    references = list(dict.fromkeys([ranking[0], *baseline]))
    tables = [compare_folds(folds, name) for name in references]
    # Neighbours in the ranking: is each step down larger than chance?
    for better, worse in zip(ranking, ranking[1:]):
        if better not in references:
            tables.append(compare_folds(folds[folds["run_name"].isin([better, worse])], better))
    comparison = pd.concat(tables)
    comparison.to_csv(reports_dir / "fold_comparison.csv", index=False)
    return comparison


if __name__ == "__main__":
    print(analyze().to_string(index=False))
