"""Tests for training and evaluation with MLflow."""

import logging

import mlflow
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from pipeline import evaluation, training
from pipeline.evaluation import evaluate_model
from pipeline.training import load_trained_model, resolve_params, train_model, train_with_config

SMALL_SVD = {"n_factors": 5, "n_epochs": 3}


def artifact_paths(run_id, folder=None):
    paths = []
    for item in MlflowClient().list_artifacts(run_id, folder):
        paths += artifact_paths(run_id, item.path) if item.is_dir else [item.path]
    return paths


class TestParams:
    def test_defaults_are_included(self):
        params = resolve_params("svd", {"n_factors": 5})
        assert params["n_factors"] == 5
        assert params["n_epochs"] == 20
        assert params["random_state"] == 42

    def test_nested_defaults_are_included(self):
        params = resolve_params("knn", {"sim_options": {"name": "cosine"}})
        assert params["sim_options"] == {"name": "cosine", "user_based": True, "min_support": 1}

    @pytest.mark.parametrize("model_type", ["svd", "nmf", "knn", "baseline"])
    def test_unknown_hyperparameter(self, model_type):
        with pytest.raises(ValueError, match="wrong_name"):
            resolve_params(model_type, {"wrong_name": 1})

    def test_unknown_model(self):
        with pytest.raises(ValueError, match="Unknown model type"):
            resolve_params("transformer", {})


@pytest.mark.usefixtures("mlflow_db")
class TestTraining:
    @pytest.mark.parametrize("model_type", ["svd", "nmf", "knn", "baseline"])
    def test_everything_is_logged(self, split, model_type):
        trainset, testset, stats = split
        params = SMALL_SVD if model_type in ("svd", "nmf") else {}
        model, run_id = train_model(
            trainset, model_type, tags={"data_sha256": stats["data_sha256"]}, **params
        )
        metrics = evaluate_model(model, testset, run_id)

        run = mlflow.get_run(run_id)
        assert run.info.status == "FINISHED"
        assert {"model_type", "seed", "cv_folds", "test_size"} <= set(run.data.params)
        assert {
            "cv_rmse_mean", "cv_rmse_std", "cv_mae_mean", "cv_mae_std",
            "test_rmse", "test_mae", "fit_time_seconds",
        } <= set(run.data.metrics)
        assert run.data.metrics["test_rmse"] == metrics["rmse"]
        assert run.data.tags["data_sha256"] == stats["data_sha256"]
        assert run.data.tags["run_source"] == "manual"
        assert run.data.tags["git_commit"]
        assert {
            "model/MLmodel", "cv_results/fold_metrics.csv", "plots/prediction_distribution.png",
        } <= set(artifact_paths(run_id))

    def test_same_input_same_result(self, split):
        trainset, testset, _ = split
        runs = [train_model(trainset, "svd", **SMALL_SVD) for _ in range(2)]
        first, second = [mlflow.get_run(run_id).data.metrics for _, run_id in runs]
        assert first["cv_rmse_mean"] == second["cv_rmse_mean"]
        assert evaluate_model(runs[0][0], testset, "", False) == evaluate_model(
            runs[1][0], testset, "", False
        )

    def test_error_marks_run_as_failed(self, split):
        with pytest.raises(ValueError):
            train_model(split[0], "svd", wrong_name=1)
        assert mlflow.search_runs()["status"].tolist() == ["FAILED"]
        assert mlflow.active_run() is None

    def test_error_in_evaluation_marks_run_as_failed(self, split, monkeypatch):
        model, run_id = train_model(split[0], "svd", **SMALL_SVD)

        def fail(predictions):
            raise RuntimeError("no plot")

        monkeypatch.setattr(evaluation, "create_error_by_rating_plot", fail)
        with pytest.raises(RuntimeError):
            evaluate_model(model, split[1], run_id)
        assert mlflow.get_run(run_id).info.status == "FAILED"

    def test_logged_model_can_be_loaded(self, split):
        model, run_id = train_model(split[0], "svd", **SMALL_SVD)
        user, movie, _ = split[1][0]

        loaded = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
        table = pd.DataFrame({"user_id": [user, "new"], "movie_id": [movie, "new"]})
        predictions = loaded.predict(table)
        assert predictions.iloc[0] == model.predict(user, movie).est
        assert predictions.between(1, 5).all()

        assert load_trained_model(run_id).predict(user, movie).est == predictions.iloc[0]

    def test_train_with_config_keeps_config(self, split):
        config = {"model_type": "svd", **SMALL_SVD}
        train_with_config(split[0], config, run_name="from_config")
        assert config["model_type"] == "svd"
        assert mlflow.search_runs()["tags.mlflow.runName"].tolist() == ["from_config"]


def test_experiment_created_by_a_parallel_task(mlflow_db, monkeypatch):
    """Runs must not go to 'Default' if another task creates the experiment first."""
    uri = mlflow.get_tracking_uri()
    expected = MlflowClient().create_experiment("parallel")
    find = MlflowClient.get_experiment_by_name
    answers = [None]  # The first search happens before the other task is done

    def find_too_early(self, name):
        return answers.pop() if answers else find(self, name)

    monkeypatch.setattr(MlflowClient, "get_experiment_by_name", find_too_early)
    training.setup_mlflow(uri, "parallel")
    with mlflow.start_run() as run:
        assert run.info.experiment_id == expected


class TestEvaluation:
    def test_empty_test_set(self, split):
        with pytest.raises(ValueError, match="empty"):
            evaluate_model(None, [], "", log_to_mlflow=False)

    def test_known_errors(self):
        from surprise import Prediction

        predictions = [
            Prediction("1", "1", 4.0, 3.0, {"was_impossible": False}),
            Prediction("1", "2", 2.0, 2.0, {"was_impossible": True}),
        ]
        metrics = evaluation.calculate_additional_metrics(predictions)
        assert metrics == {"mse": 0.5, "mape": 12.5, "coverage": 50.0}


class TestGitCommit:
    @pytest.mark.parametrize("packed", [False, True])
    def test_read_without_git(self, monkeypatch, tmp_path, packed):
        def no_git(*args, **kwargs):
            raise FileNotFoundError("git")

        git_dir = tmp_path / ".git"
        (git_dir / "refs/heads").mkdir(parents=True)
        (git_dir / "HEAD").write_text("ref: refs/heads/main\n")
        if packed:
            (git_dir / "packed-refs").write_text("# comment\nabc123 refs/heads/main\n")
        else:
            (git_dir / "refs/heads/main").write_text("abc123\n")
        monkeypatch.setattr(training.subprocess, "run", no_git)
        monkeypatch.setattr(training, "BASE_DIR", tmp_path)
        assert training.get_git_commit() == "abc123"

        monkeypatch.setattr(training, "BASE_DIR", tmp_path / "nowhere")
        assert training.get_git_commit() == "unknown"


def test_logs_survive_mlflow_setup(mlflow_db):
    from pipeline.logs import configure_logging

    configure_logging()
    assert logging.getLogger("pipeline.training").isEnabledFor(logging.INFO)
