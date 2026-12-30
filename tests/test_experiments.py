"""Tests for the experiment runner and the analysis."""

import mlflow
import pandas as pd
import pytest

from experiments import run_experiments as runner
from experiments.analyze_results import analyze, compare_folds
from pipeline.config import EXPERIMENT_CONFIGS
from pipeline.training import resolve_params

SMALL_CONFIGS = [
    {"model_type": "baseline"},
    {"model_type": "svd", "n_factors": 5, "n_epochs": 3},
]


def test_configurations_are_valid_and_unique():
    names = [runner.get_run_name(config) for config in EXPERIMENT_CONFIGS]
    assert len(names) == len(set(names)) >= 5
    for config in EXPERIMENT_CONFIGS:
        resolve_params(config["model_type"], {k: v for k, v in config.items() if k != "model_type"})


@pytest.mark.usefixtures("mlflow_db")
class TestRunner:
    def test_failed_experiment_does_not_stop_the_others(self, tmp_path):
        broken = {"model_type": "svd", "wrong_name": 1}
        results = runner.run_all_experiments([broken, *SMALL_CONFIGS])
        assert ["error" in result for result in results] == [True, False, False]

        summary = runner.generate_experiment_report(results, tmp_path / "summary.md")
        assert "3 experiments, 2 successful, 1 failed" in summary
        assert "wrong_name" in summary

    @pytest.mark.parametrize("broken,exit_code", [(False, 0), (True, 1)])
    def test_exit_code(self, monkeypatch, broken, exit_code):
        results = [{"config": SMALL_CONFIGS[0], "metrics": dict.fromkeys(
            ["cv_rmse_mean", "cv_rmse_std", "cv_mae_mean", "test_rmse", "test_mae",
             "fit_time_seconds"], 1.0)}]
        if broken:
            results.append({"config": SMALL_CONFIGS[1], "error": "broken"})
        monkeypatch.setattr("sys.argv", ["run_experiments"])
        monkeypatch.setattr(runner, "setup_mlflow", lambda: None)
        monkeypatch.setattr(runner, "run_all_experiments", lambda: results)
        monkeypatch.setattr(runner, "compare_runs", lambda top_n: [])
        monkeypatch.setattr(runner, "export_experiments", lambda: pd.DataFrame())
        assert runner.main() == exit_code

    def test_export_and_analysis(self, tmp_path):
        for _ in range(2):  # Repeated runs are exported once
            results = runner.run_all_experiments(SMALL_CONFIGS)
        table = runner.export_experiments(tmp_path)

        assert set(table["run_id"]) == {result["run_id"] for result in results}
        saved = pd.read_csv(tmp_path / "experiments.csv").set_index("run_id")
        for run_id in saved.index:
            logged = mlflow.get_run(run_id).data.metrics
            assert saved.loc[run_id, "test_rmse"] == pytest.approx(logged["test_rmse"])
        assert len(pd.read_csv(tmp_path / "fold_metrics.csv")) == 2 * 5

        analyze(tmp_path)
        assert (tmp_path / "figures/cv_rmse.png").exists()
        assert (tmp_path / "fold_comparison.csv").exists()

    def test_nothing_to_export(self, tmp_path):
        with pytest.raises(ValueError, match="No finished experiments"):
            runner.export_experiments(tmp_path)


def test_compare_folds():
    folds = pd.DataFrame({
        "run_name": ["a"] * 3 + ["b"] * 3,
        "fold": [1, 2, 3] * 2,
        "rmse": [0.90, 0.92, 0.94, 0.91, 0.94, 0.93],
    })
    row = compare_folds(folds, "a").iloc[0]
    assert row["mean_difference"] == pytest.approx(0.02 / 3)
    assert row["folds_worse"] == 2
