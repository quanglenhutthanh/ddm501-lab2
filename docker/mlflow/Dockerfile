# MLflow tracking server, with the same package versions as the pipeline
FROM python:3.10-slim AS builder
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
COPY requirements.txt .
RUN /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

FROM python:3.10-slim
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN useradd --create-home mlflow && install -d -o mlflow -g mlflow /mlflow/artifacts
USER mlflow
WORKDIR /mlflow
EXPOSE 5000
