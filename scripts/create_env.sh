#!/usr/bin/env bash
# Create .env from .env.example with random passwords and keys.
# Ports can be given as variables: MLFLOW_PORT=5050 ./scripts/create_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -e .env ]; then
    echo ".env already exists, nothing was changed" >&2
    exit 1
fi

umask 077 # Only the current user can read the file
hex() { openssl rand -hex 16; }
fernet() { openssl rand -base64 32 | tr '+/' '-_'; } # Format required by Airflow

sed -e "s|^MLFLOW_PORT=.*|MLFLOW_PORT=${MLFLOW_PORT:-5000}|" \
    -e "s|^AIRFLOW_PORT=.*|AIRFLOW_PORT=${AIRFLOW_PORT:-8080}|" \
    -e "s|^POSTGRES_PASSWORD=.*|POSTGRES_PASSWORD=$(hex)|" \
    -e "s|^AIRFLOW_ADMIN_PASSWORD=.*|AIRFLOW_ADMIN_PASSWORD=$(hex)|" \
    -e "s|^AIRFLOW_FERNET_KEY=.*|AIRFLOW_FERNET_KEY=$(fernet)|" \
    -e "s|^AIRFLOW_SECRET_KEY=.*|AIRFLOW_SECRET_KEY=$(hex)|" \
    .env.example > .env
echo "Created .env. The Airflow login is in AIRFLOW_ADMIN_USER and AIRFLOW_ADMIN_PASSWORD."
