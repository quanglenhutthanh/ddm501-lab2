#!/bin/bash
# Runs once, when the Postgres volume is created. Airflow uses the default
# database; MLflow gets its own.
set -e
createdb --username "$POSTGRES_USER" mlflow
