"""Tests for the Airflow DAG. They run in the Airflow container."""

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest

pytest.importorskip(
    "airflow", reason="Airflow is not installed here; run this file in the Airflow container"
)

DAGS_DIR = Path(__file__).resolve().parent.parent / "dags"


@pytest.fixture(scope="module")
def dag():
    from airflow.models import DagBag

    bag = DagBag(str(DAGS_DIR), include_examples=False)
    assert bag.import_errors == {}
    return bag.dags["ml_training_pipeline"]


def test_task_order(dag):
    order = {task.task_id: task.downstream_task_ids for task in dag.tasks}
    training = {"train_svd", "train_nmf", "train_knn"}
    assert order == {
        "ingest": {"validate"},
        "validate": {"preprocess"},
        "preprocess": training,
        **{task_id: {"evaluate"} for task_id in training},
        "evaluate": {"register"},
        "register": {"cleanup"},
        "cleanup": set(),
    }


def test_schedule(dag):
    import pendulum
    from airflow.timetables.base import DataInterval, TimeRestriction

    assert dag.catchup is False
    assert dag.max_active_runs == 1
    assert dag.timezone.name == "Asia/Ho_Chi_Minh"

    # The run after Sunday 6 December 2026 starts on Sunday 13 December at 02:00
    sunday = pendulum.datetime(2026, 12, 6, 2, tz="Asia/Ho_Chi_Minh")
    following = dag.timetable.next_dagrun_info(
        last_automated_data_interval=DataInterval(sunday.subtract(weeks=1), sunday),
        restriction=TimeRestriction(earliest=None, latest=None, catchup=True),
    )
    assert following.run_after == pendulum.datetime(2026, 12, 13, 2, tz="Asia/Ho_Chi_Minh")


def test_every_task_has_retries_and_a_timeout(dag):
    for task in dag.tasks:
        assert task.retries > 0
        assert task.retry_delay > timedelta(0)
        assert task.execution_timeout is not None


def test_bad_data_fails_without_retry(dag, ratings, tmp_path):
    from airflow.exceptions import AirflowFailException

    class FakeTaskInstance:
        def xcom_pull(self, task_ids):
            return str(tmp_path / "bad.csv")

    ratings.loc[0, "rating"] = 9
    ratings.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(AirflowFailException, match="outside 1-5"):
        dag.get_task("validate").python_callable(ti=FakeTaskInstance())


def test_parsing_does_not_import_heavy_packages():
    code = (
        "import sys, ml_training_dag; "
        "print([name for name in ('mlflow', 'surprise') if name in sys.modules])"
    )
    path = os.pathsep.join([str(DAGS_DIR), str(DAGS_DIR.parent)])
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": path}, capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip().endswith("[]")
