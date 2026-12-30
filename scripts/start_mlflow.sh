#!/bin/sh
# Start the MLflow tracking server without Docker.
# Port 5001 by default: macOS AirPlay Receiver already uses 5000.
cd "$(dirname "$0")/.." || exit 1

if [ -x venv/bin/python ]; then PYTHON=venv/bin/python; else PYTHON=python; fi

# Runs, params and metrics go to mlflow.db; files go to mlartifacts/.
# --artifacts-destination makes clients upload files through the server.
exec "$PYTHON" -m mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --artifacts-destination ./mlartifacts \
  --host 127.0.0.1 --port "${MLFLOW_PORT:-5001}"
