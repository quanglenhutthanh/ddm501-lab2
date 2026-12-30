"""Tests for choosing, registering and promoting models."""

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from pipeline import registry
from pipeline.config import REGISTERED_MODEL_NAME
from pipeline.evaluation import evaluate_model
from pipeline.exceptions import RegistryError
from pipeline.registry import (
    compare_runs,
    find_best_run,
    get_production_model,
    list_registered_models,
    register_best_model,
)
from pipeline.training import train_model

pytestmark = pytest.mark.usefixtures("mlflow_db")

PARAMS = {"seed": "42", "test_size": "0.2", "cv_folds": "5"}


@pytest.fixture
def add_run(monkeypatch):
    """Create runs with chosen metrics; models are not needed to test the decisions."""

    def register_without_files(uri, name):
        client = MlflowClient()
        if not client.search_registered_models(f"name = '{name}'"):
            client.create_registered_model(name)
        run_id = uri.split("/")[1]
        return client.create_model_version(name, source=f"runs:/{run_id}/model", run_id=run_id)

    monkeypatch.setattr(registry.mlflow, "register_model", register_without_files)

    def add(cv, test, data="A", status="FINISHED", **params):
        with mlflow.start_run(tags={"data_sha256": data}) as run:
            mlflow.log_params({**PARAMS, **params})
            metrics = {"cv_rmse_mean": cv, "test_rmse": test}
            mlflow.log_metrics({k: v for k, v in metrics.items() if v is not None})
        MlflowClient().set_terminated(run.info.run_id, status)
        return run.info.run_id

    return add


def versions():
    return MlflowClient().search_model_versions(f"name = '{REGISTERED_MODEL_NAME}'")


class TestFindBestRun:
    def test_uses_cross_validation_not_test_set(self, add_run):
        best = add_run(cv=0.90, test=0.95)
        add_run(cv=0.91, test=0.80)
        assert find_best_run()["run_id"] == best

    def test_ignores_runs_that_cannot_be_compared(self, add_run):
        valid = add_run(cv=0.95, test=0.95)
        add_run(cv=0.1, test=0.1, status="FAILED")
        add_run(cv=0.1, test=None)
        add_run(cv=float("nan"), test=0.1)
        add_run(cv=0.1, test=0.1, seed="7")
        add_run(cv=0.1, test=0.1, data="B")
        assert find_best_run(data_sha256="A")["run_id"] == valid

    def test_defaults_to_newest_data(self, add_run):
        add_run(cv=0.1, test=0.1, data="old")
        new = add_run(cv=0.9, test=0.9, data="new")
        assert find_best_run()["run_id"] == new

    def test_no_runs(self):
        with pytest.raises(RegistryError, match="No valid runs"):
            find_best_run()

    def test_unknown_experiment(self):
        with pytest.raises(RegistryError, match="not found"):
            find_best_run("missing")

    def test_compare_runs_is_sorted(self, add_run):
        for cv in (0.93, 0.91, 0.92):
            add_run(cv=cv, test=0.9)
        assert [r["metrics"]["cv_rmse_mean"] for r in compare_runs(top_n=2)] == [0.91, 0.92]


class TestPromotion:
    def test_first_model_becomes_champion(self, add_run):
        run_id = add_run(cv=0.9, test=0.9)
        result = register_best_model()
        assert result["promoted"] is True
        assert result["stage"] == "champion"
        assert get_production_model()["run_id"] == run_id
        assert list_registered_models()[0]["aliases"] == {"champion": "1"}

    def test_better_model_is_promoted(self, add_run):
        add_run(cv=0.92, test=0.92)
        register_best_model()
        better = add_run(cv=0.90, test=0.91)
        assert register_best_model()["promoted"] is True
        assert get_production_model()["run_id"] == better

    @pytest.mark.parametrize("test_rmse", [0.93, 0.92, 0.92 - 1e-9])
    def test_model_that_is_not_better_is_not_promoted(self, add_run, test_rmse):
        champion = add_run(cv=0.92, test=0.92)
        register_best_model()
        add_run(cv=0.90, test=test_rmse)
        result = register_best_model()
        assert result["promoted"] is False
        assert result["stage"] is None
        assert get_production_model()["run_id"] == champion
        assert len(versions()) == 2

    def test_running_again_changes_nothing(self, add_run):
        add_run(cv=0.9, test=0.9)
        first, second = register_best_model(), register_best_model()
        assert second["promoted"] is False
        assert second["version"] == first["version"]
        assert second["stage"] == "champion"
        assert len(versions()) == 1

    def test_repeated_training_is_not_registered(self, add_run):
        first = add_run(cv=0.9, test=0.9)
        register_best_model()
        add_run(cv=0.9 - 1e-12, test=0.9)
        assert register_best_model()["run_id"] == first
        assert len(versions()) == 1

    def test_server_error_is_not_treated_as_no_champion(self, add_run, monkeypatch):
        from mlflow.exceptions import MlflowException

        def fail(self, name):
            raise MlflowException("server down")

        add_run(cv=0.9, test=0.9)
        monkeypatch.setattr(MlflowClient, "get_registered_model", fail)
        with pytest.raises(MlflowException, match="server down"):
            register_best_model()


class TestNewData:
    def test_test_set_is_required(self, add_run):
        add_run(cv=0.9, test=0.9, data="old")
        register_best_model()
        add_run(cv=0.9, test=0.9, data="new")
        with pytest.raises(RegistryError, match="Pass the new test set"):
            register_best_model()

    def test_champion_is_evaluated_on_new_test_set(self, split):
        trainset, testset, _ = split
        new_testset = testset[: len(testset) // 2]
        for data, tests in (("old", testset), ("new", new_testset)):
            model, run_id = train_model(
                trainset, "svd", tags={"data_sha256": data}, n_factors=5, n_epochs=3
            )
            evaluate_model(model, tests, run_id)
            result = register_best_model(data_sha256=data, testset=tests)

        # Same model twice, so on the same test set the new one is not better
        assert result["promoted"] is False
        assert get_production_model()["version"] == "1"
        champion = MlflowClient().get_model_version(REGISTERED_MODEL_NAME, "1")
        assert "may have been trained on some of these ratings" in champion.tags["reevaluation"]

        predictor = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL_NAME}@champion")
        assert predictor.metadata.signature is not None
