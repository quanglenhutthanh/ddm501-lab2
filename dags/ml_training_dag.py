"""
Airflow DAG for ML Training Pipeline.

This DAG retrains the movie rating models every week:

    ingest -> validate -> preprocess -> train_svd, train_nmf, train_knn (parallel)
           -> evaluate -> register -> cleanup

The tasks only call functions of the pipeline package. Data is passed between
them as files in a folder of the DAG run; XCom only holds its path and run IDs.

To train on another rating file, trigger the DAG with a configuration:

    {"ratings_path": "/opt/airflow/data/new_ratings.csv"}
"""

import re
import shutil
from datetime import timedelta
from pathlib import Path

import pendulum
from airflow import DAG
from airflow.exceptions import AirflowFailException
from airflow.models.param import Param
from airflow.operators.python import PythonOperator

# config.py is light. The other pipeline modules import MLflow and Surprise, so
# they are imported inside the tasks to keep DAG parsing fast.
from pipeline.config import (
    AIRFLOW_DAG_ID,
    AIRFLOW_SCHEDULE,
    AIRFLOW_TIMEZONE,
    PIPELINE_MODEL_TYPES,
    RUNS_DIR,
)

default_args = {
    "owner": "mlops-team",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "execution_timeout": timedelta(minutes=30),
}


# =============================================================================
# Task Functions
# =============================================================================
def ingest_task(params, run_id, **context):
    """Copy the raw ratings into the folder of this DAG run and return its path."""
    from pipeline.data_ingestion import ingest_ratings

    # A manual run ID contains characters such as ':' and '+'
    run_dir = RUNS_DIR / re.sub(r"[^A-Za-z0-9_.-]", "_", run_id)
    return str(ingest_ratings(params["ratings_path"], run_dir))


def validate_task(ti, **context):
    """Stop the DAG if the ratings are not good enough to train on."""
    from pipeline.data_ingestion import load_ratings
    from pipeline.exceptions import DataValidationError
    from pipeline.validation import validate_ratings

    try:
        validate_ratings(load_ratings(ti.xcom_pull(task_ids="ingest")))
    except DataValidationError as e:
        # Trying again cannot repair the data, so skip the retries
        raise AirflowFailException(str(e)) from e


def preprocess_task(ti, **context):
    """Clean and split the ratings, and return the folder of the split."""
    from pipeline.data_ingestion import load_ratings
    from pipeline.preprocessing import load_split, preprocess_data, save_split

    raw_path = Path(ti.xcom_pull(task_ids="ingest"))
    split_dir = save_split(load_ratings(raw_path), raw_path.parent)
    preprocess_data(*load_split(split_dir))
    return str(split_dir)


def train_task(model_type, ti, ds, **context):
    """Train one model type and return its MLflow run ID."""
    from pipeline.data_ingestion import compute_sha256
    from pipeline.preprocessing import load_split
    from pipeline.training import get_default_params, setup_mlflow, train_model

    setup_mlflow()
    trainset, _ = load_split(ti.xcom_pull(task_ids="preprocess"))
    _, mlflow_run_id = train_model(
        trainset,
        model_type=model_type,
        run_name=f"airflow_{model_type}_{ds}",
        tags={
            "run_source": "airflow",
            "data_sha256": compute_sha256(ti.xcom_pull(task_ids="ingest")),
            "airflow_run_id": context["run_id"],
        },
        **get_default_params(model_type),
    )
    return mlflow_run_id


def evaluate_task(ti, **context):
    """Evaluate the trained models on the test set."""
    from pipeline.evaluation import evaluate_model
    from pipeline.preprocessing import load_split
    from pipeline.training import load_trained_model, setup_mlflow

    setup_mlflow()
    _, testset = load_split(ti.xcom_pull(task_ids="preprocess"))
    for model_type in PIPELINE_MODEL_TYPES:
        mlflow_run_id = ti.xcom_pull(task_ids=f"train_{model_type}")
        evaluate_model(load_trained_model(mlflow_run_id), testset, mlflow_run_id)


def register_task(ti, **context):
    """Register the best model and promote it if it beats the champion."""
    from pipeline.data_ingestion import compute_sha256
    from pipeline.preprocessing import load_split
    from pipeline.registry import register_best_model
    from pipeline.training import setup_mlflow

    setup_mlflow()
    _, testset = load_split(ti.xcom_pull(task_ids="preprocess"))
    result = register_best_model(
        data_sha256=compute_sha256(ti.xcom_pull(task_ids="ingest")), testset=testset
    )
    return {key: result[key] for key in ("run_id", "version", "promoted", "reason")}


def cleanup_task(ti, **context):
    """Delete the files of this DAG run. After a failure they are kept, for retries."""
    shutil.rmtree(Path(ti.xcom_pull(task_ids="ingest")).parent, ignore_errors=True)


# =============================================================================
# DAG Definition
# =============================================================================
with DAG(
    AIRFLOW_DAG_ID,
    default_args=default_args,
    description="ML Training Pipeline for Movie Rating Prediction",
    doc_md=__doc__,
    schedule=AIRFLOW_SCHEDULE,
    start_date=pendulum.datetime(2026, 1, 1, tz=AIRFLOW_TIMEZONE),
    catchup=False,
    max_active_runs=1,
    params={
        "ratings_path": Param(
            None, type=["null", "string"], description="Rating file; empty for MovieLens 100K"
        )
    },
    tags=["ml", "training", "movie-rating"],
) as dag:
    ingest = PythonOperator(task_id="ingest", python_callable=ingest_task)
    validate = PythonOperator(task_id="validate", python_callable=validate_task)
    preprocess = PythonOperator(task_id="preprocess", python_callable=preprocess_task)
    train = [
        PythonOperator(
            task_id=f"train_{model_type}",
            python_callable=train_task,
            op_kwargs={"model_type": model_type},
        )
        for model_type in PIPELINE_MODEL_TYPES
    ]
    evaluate = PythonOperator(task_id="evaluate", python_callable=evaluate_task)
    register = PythonOperator(task_id="register", python_callable=register_task)
    cleanup = PythonOperator(task_id="cleanup", python_callable=cleanup_task)

    ingest >> validate >> preprocess >> train >> evaluate >> register >> cleanup
