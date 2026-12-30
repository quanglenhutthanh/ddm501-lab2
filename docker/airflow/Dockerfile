# Airflow with the packages of the ML pipeline.
# The project code is not copied: docker-compose.yml mounts it.
FROM apache/airflow:2.10.5-python3.10

# scikit-surprise has no prebuilt wheel and must be compiled
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
USER airflow

# Naming the Airflow version keeps pip from replacing it
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}" -r /tmp/requirements.txt

# Named volumes take over the owner of these folders
RUN mkdir -p /opt/airflow/data /opt/airflow/runs
