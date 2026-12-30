# Movie Rating ML Pipeline

DDM501 - Lab 2: ML Pipeline & Experiment Tracking

A reproducible training pipeline for the movie rating model of Lab 1. It compares SVD, NMF and KNN models on [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/), tracks every run in MLflow, retrains weekly with Airflow, and keeps the best model in a registry.

**Best model:** SVD, cross-validation RMSE 0.9238, test RMSE 0.9157. See the [experiment report](reports/EXPERIMENT_REPORT.md) for all 12 experiments.

## Architecture

```
            Airflow DAG (weekly)  or  python -m pipeline.run_pipeline
                                   │
 ingest ─► validate ─► preprocess ─┬─► train SVD ─┬─► evaluate ─► register
                                   ├─► train NMF ─┤
                                   └─► train KNN ─┘
                                          │              │           │
                                          ▼              ▼           ▼
                                   MLflow: parameters, metrics, models, registry
```

| Stage | Module | What it does |
|---|---|---|
| Ingestion | `pipeline/data_ingestion.py` | Downloads the data (3 attempts, checksum), or takes a given file |
| Validation | `pipeline/validation.py` | Checks columns, empty values, rating range, repeated pairs, number of rows. Bad data stops the pipeline |
| Preprocessing | `pipeline/preprocessing.py` | Cleans the ratings and makes the 80/20 split |
| Training | `pipeline/training.py` | 5-fold cross-validation, then training on all training ratings |
| Evaluation | `pipeline/evaluation.py` | Test metrics and charts |
| Registry | `pipeline/registry.py` | Registers the best model and decides whether it becomes the champion |

**No feature engineering stage.** The assignment lists one, but collaborative filtering learns only from (user, movie, rating) triples. The models build their own features: the latent factors of SVD and NMF, and the similarities of KNN.

**How the champion is chosen.** The best run is the one with the lowest cross-validation RMSE on the current data. It gets the alias `champion` only if its test RMSE is lower than that of the current champion. If the data has changed, the champion is first evaluated on the new test set. Because it may have been trained on some of those ratings, its result can look better than it is.

## Prerequisites

- **With Docker:** Docker with Docker Compose v2, and about 4 GB of memory for Docker
- **Without Docker:** Python 3.10 and a C compiler, because `scikit-surprise` is compiled during installation
  - Ubuntu: `sudo apt install build-essential python3-venv`
  - macOS: `xcode-select --install`
  - Windows: use WSL2 with Ubuntu

## Quick Start with Docker

```bash
./scripts/create_env.sh        # Creates .env with random passwords
docker compose up -d --build   # The first build takes several minutes
docker compose ps              # All services should become "healthy"
```

| Service | URL | Login |
|---|---|---|
| MLflow | http://localhost:5000 | None |
| Airflow | http://localhost:8080 | `AIRFLOW_ADMIN_USER` and `AIRFLOW_ADMIN_PASSWORD` in `.env` |

On macOS, port 5000 is often used by AirPlay Receiver. Choose another port when creating `.env`:

```bash
MLFLOW_PORT=5050 ./scripts/create_env.sh
```

`docker compose down` stops the services and keeps all runs and models. Adding `-v` deletes them.

## Weekly Training with Airflow

The DAG `ml_training_pipeline` runs every Sunday at 02:00 (Asia/Ho_Chi_Minh). It is paused at first:

```bash
# Turn on the schedule. The run of last Sunday starts immediately
docker compose exec airflow-scheduler airflow dags unpause ml_training_pipeline

# Start a run now
docker compose exec airflow-scheduler airflow dags trigger ml_training_pipeline
```

To train on new ratings, copy a file into the data volume and pass its path. The file is a CSV with the columns `user_id`, `movie_id` and `rating`, or has the format of the MovieLens `u.data` file.

```bash
docker compose cp new_ratings.csv airflow-scheduler:/opt/airflow/data/new_ratings.csv
docker compose exec airflow-scheduler airflow dags trigger ml_training_pipeline \
  --conf '{"ratings_path": "/opt/airflow/data/new_ratings.csv"}'
```

**MovieLens 100K never changes.** Without new data, the weekly run therefore gives the same metrics every time, and the champion stays the same. This is expected.

## Installation without Docker

```bash
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Store runs in a local file, without a server
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
```

To run an MLflow server without Docker, use `./scripts/start_mlflow.sh` in a second terminal and set `MLFLOW_TRACKING_URI=http://localhost:5001`. Another port can be chosen with `MLFLOW_PORT`.

To use the MLflow server from Docker instead, set `MLFLOW_TRACKING_URI=http://localhost:5000` (or your `MLFLOW_PORT`).

### Run the pipeline

```bash
python -m pipeline.run_pipeline                                   # SVD
python -m pipeline.run_pipeline --model-type svd --n-factors 50   # Other parameters
python -m pipeline.run_pipeline --model-type all --register       # Same steps as the DAG
```

### Run the experiments

```bash
python -m experiments.run_experiments    # 12 experiments, about 1-2 minutes
python -m experiments.analyze_results    # Charts and fold-by-fold comparison
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

The configurations are in `EXPERIMENT_CONFIGS` in `pipeline/config.py`. The results are exported from MLflow to `reports/`. The exit code is 1 if an experiment failed.

### Use the champion

```python
import mlflow
import pandas as pd

mlflow.set_tracking_uri("http://localhost:5000")
model = mlflow.pyfunc.load_model("models:/movie-rating-model@champion")
model.predict(pd.DataFrame({"user_id": ["196"], "movie_id": ["242"]}))  # 3.95
```

IDs are strings, as in Lab 1.

## What is Tracked in MLflow

| | |
|---|---|
| Parameters | Model type, all hyperparameters including defaults, seed, number of folds, test share |
| Metrics | `cv_rmse_mean`, `cv_rmse_std`, `cv_mae_mean`, `cv_mae_std`, `test_rmse`, `test_mae`, `fit_time_seconds`, `model_size_mb` and others |
| Artifacts | Model, results of each fold (CSV), two charts |
| Tags | `data_sha256`, `git_commit`, `run_source` (`manual`, `experiments` or `airflow`) |

`git_commit` is the last commit. Changes that were not committed are not visible in it.

## Running Tests

```bash
pytest tests/ -v
pytest tests/ -v --cov=pipeline --cov=experiments
```

The tests need no network and no MLflow server. The DAG tests are skipped if Airflow is not installed; the Airflow container runs all tests:

```bash
docker compose exec airflow-scheduler python -m pytest tests/ -p no:cacheprovider
```

## Configuration

| Environment variable | Default | Description |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow server or database |
| `MLFLOW_EXPERIMENT_NAME` | `movie-rating-prediction` | Experiment for all runs |
| `RATINGS_PATH` | MovieLens 100K | Rating file to train on |
| `MIN_RATINGS` | `10000` | Smallest number of ratings accepted |
| `DATA_DIR` | `data/` | Folder for downloaded data |

The ports and passwords of the Docker services are in `.env`.

## Troubleshooting

| Problem | Solution |
|---|---|
| `run ./scripts/create_env.sh first` | `.env` is missing. Run the script |
| Port 5000 or 8080 is already in use | Change `MLFLOW_PORT` or `AIRFLOW_PORT` in `.env`, then `docker compose up -d` |
| `mounts denied` on macOS | `cd` to the project with the exact upper and lower case letters, such as `/Users/...` |
| MLflow answers with status 403 on macOS | AirPlay Receiver is answering. Use another `MLFLOW_PORT` |
| Password error after creating a new `.env` | The database keeps its first password. `docker compose down -v` starts again, and deletes all runs |
| A DAG run failed at `validate` | The rating file has problems. The task log lists all of them |

## Project Structure

```
├── pipeline/                 # Pipeline stages, used by the DAG and the scripts
│   ├── config.py             # Settings and model configurations
│   ├── data_ingestion.py     # Download, reading, split
│   ├── validation.py         # Data quality checks
│   ├── preprocessing.py      # Cleaning, train/test files
│   ├── training.py           # Cross-validation and training
│   ├── evaluation.py         # Test metrics and charts
│   ├── registry.py           # Best model and champion
│   ├── pyfunc_model.py       # Surprise model as MLflow model
│   ├── run_pipeline.py       # Complete pipeline in one command
│   ├── exceptions.py
│   └── logs.py
├── dags/ml_training_dag.py   # Weekly Airflow DAG
├── experiments/
│   ├── run_experiments.py    # Runs and exports all experiments
│   └── analyze_results.py    # Charts and fold-by-fold comparison
├── reports/                  # Report, exported results, charts, screenshots
├── tests/
├── docker/                   # Images for Airflow and MLflow, database setup
├── scripts/
│   ├── create_env.sh         # Creates .env
│   ├── setup_mlflow.py       # Checks the connection to MLflow
│   └── start_mlflow.sh       # MLflow server without Docker
├── docker-compose.yml
└── requirements.txt
```

## Notes

- The versions differ from the starter code: Airflow 2.10.5 instead of 2.8.0, MLflow 2.22.0 instead of 2.9.2, and `scikit-surprise` 1.1.4 instead of 1.1.3.
- The starter code used the registry stage `Production`. MLflow has deprecated stages, so this project uses the alias `champion`.
- The data and the trained models are not in this repository. Surprise models contain the ratings they were trained on, and the MovieLens license does not allow redistribution.
- MLflow has no login. The ports are open only on your own computer; do not expose them to a network.
- Only load models you trust: they are Python pickle files, which can run code when opened.

## Team

| Name | GitHub | Contribution |
|---|---|---|
| Đỗ Hoàng Tỷ Phú | [@dofu18](https://github.com/dofu18) | First version of training, evaluation and MLflow experiments, MLflow server script |
| Bùi Đặng Minh Quân | [@quanminhdangbui1](https://github.com/quanminhdangbui1) | Data stages, final training, evaluation and registry, Airflow DAG, Docker Compose, tests, experiment report, README |
| Lê Nhựt Thanh Quang | [@quanglenhutthanh](https://github.com/quanglenhutthanh) | First version of training, evaluation and MLflow experiments, MLflow server script |
| Nguyễn Xuân Trường | [@truong0204](https://github.com/truong0204) | Data stages, final training, evaluation and registry, Airflow DAG, Docker Compose, tests, experiment report, README |

## Data Source

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19. https://doi.org/10.1145/2827872
