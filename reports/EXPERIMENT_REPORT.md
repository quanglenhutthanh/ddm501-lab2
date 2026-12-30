# Experiment Report

DDM501 - Lab 2: ML Pipeline & Experiment Tracking

**Result:** SVD with 100 factors, 50 epochs and regularization 0.1 is the best of 12 configurations, with a cross-validation RMSE of 0.9238. The baseline without personal taste reaches 0.9478. The best model was better than every other configuration in all 5 folds, and is registered as `movie-rating-model@champion`.

## 1. Setup

- **Data:** MovieLens 100K: 100,000 ratings (1 to 5) from 943 users on 1,682 movies. The SHA-256 of the rating file is stored with every run.
- **Split:** 80,000 training and 20,000 test ratings, made once with seed 42. All experiments use the same split.
- **Choosing a model:** mean RMSE of 5-fold cross-validation (CV) on the training ratings, with the same folds for every experiment.
- **Test set:** only for reporting, and for deciding whether a new model replaces the champion. It was not used to choose hyperparameters.
- **Models:** `BaselineOnly` (global mean plus user and movie biases) as a reference, and `SVD`, `NMF` and `KNNBasic` from Surprise.

These numbers cannot be compared directly with the RMSE of 0.9350 in Lab 1. Lab 1 ran cross-validation on all 100,000 ratings, so each model learned from 80,000 ratings. Here, each fold learns from 64,000. The Lab 1 configuration (100 factors, 20 epochs, regularization 0.02) reaches 0.9451 in this setup.

## 2. Results

Sorted by CV RMSE; lower is better. "CV std" is the standard deviation between the 5 folds.

| # | Configuration | CV RMSE | CV std | CV MAE | Test RMSE | Test MAE | Fit time (s) | Size (MB) |
|---|---|---|---|---|---|---|---|---|
| 1 | **SVD, 100 factors, 50 epochs, regularization 0.1** | 0.9238 | 0.0083 | 0.7313 | 0.9157 | 0.7222 | 0.95 | 4.1 |
| 2 | SVD, 100 factors, 20 epochs, regularization 0.02 | 0.9451 | 0.0081 | 0.7465 | 0.9382 | 0.7372 | 0.71 | 4.1 |
| 3 | SVD, 50 factors, 20 epochs, regularization 0.02 | 0.9452 | 0.0076 | 0.7464 | 0.9309 | 0.7329 | 0.22 | 3.1 |
| 4 | BaselineOnly | 0.9478 | 0.0078 | 0.7521 | 0.9421 | 0.7462 | 0.07 | 2.2 |
| 5 | SVD, 100 factors, 50 epochs, regularization 0.02 | 0.9722 | 0.0076 | 0.7635 | 0.9695 | 0.7578 | 1.07 | 4.1 |
| 6 | NMF, 15 factors, 100 epochs | 0.9735 | 0.0076 | 0.7643 | 0.9555 | 0.7498 | 0.88 | 2.4 |
| 7 | NMF, 15 factors, 50 epochs | 0.9767 | 0.0086 | 0.7667 | 0.9654 | 0.7580 | 0.45 | 2.4 |
| 8 | KNN, k=40, msd, item-based | 0.9875 | 0.0056 | 0.7824 | 0.9741 | 0.7699 | 0.12 | 23.0 |
| 9 | KNN, k=40, msd, user-based | 0.9905 | 0.0099 | 0.7829 | 0.9775 | 0.7704 | 0.07 | 8.9 |
| 10 | KNN, k=40, cosine, user-based | 1.0231 | 0.0115 | 0.8103 | 1.0152 | 0.8015 | 0.11 | 8.9 |
| 11 | KNN, k=20, cosine, user-based | 1.0304 | 0.0106 | 0.8154 | 1.0233 | 0.8075 | 0.12 | 8.9 |
| 12 | NMF, 50 factors, 50 epochs | 1.0348 | 0.0121 | 0.7890 | 1.0245 | 0.7811 | 0.77 | 3.1 |

![CV RMSE of all experiments](figures/cv_rmse.png)

All parameters, run IDs and exact values are in [experiments.csv](experiments.csv). The results of each fold are in [fold_metrics.csv](fold_metrics.csv).

## 3. Analysis

### Which hyperparameters matter?

Each row changes one setting and keeps the others fixed.

| Change | CV RMSE | Effect |
|---|---|---|
| SVD: regularization 0.02 → 0.1 (50 epochs) | 0.9722 → 0.9238 | **-0.0484** |
| SVD: 20 → 50 epochs (regularization 0.02) | 0.9451 → 0.9722 | +0.0270 |
| SVD: 50 → 100 factors (20 epochs) | 0.9452 → 0.9451 | -0.0001 |
| NMF: 15 → 50 factors | 0.9767 → 1.0348 | **+0.0581** |
| NMF: 50 → 100 epochs | 0.9767 → 0.9735 | -0.0032 |
| KNN: cosine → MSD similarity | 1.0231 → 0.9905 | -0.0326 |
| KNN: 20 → 40 neighbours | 1.0304 → 1.0231 | -0.0073 |
| KNN: user-based → item-based | 0.9905 → 0.9875 | -0.0030 |

- **Overfitting control matters most.** A user has about 85 training ratings on average, but SVD learns 100 factors for each. With weak regularization, 30 more epochs make the model worse, which is a typical sign of overfitting. With stronger regularization, the same number of epochs gives the best result.
- **NMF with 50 factors is the worst model.** With 15 factors it is much better, which also points to overfitting. NMF here has no user and movie biases, so it must spend factors on them. This may be why even its best result is behind the baseline.
- **For KNN, the similarity measure matters more than the number of neighbours.** Cosine compares only the direction of two rating vectors. If two users share few movies, or one always rates 2 and the other always 4, they still look very similar. MSD uses the actual rating differences.

The reasons above are explanations that fit the numbers. Training error was not logged, so overfitting was not measured directly.

### How much better than the baseline?

The best model improves the CV RMSE from 0.9478 to 0.9238 (-0.0240, or 2.5%), and the test RMSE from 0.9421 to 0.9157 (-0.0264, or 2.8%).

Only the three best SVD configurations beat the baseline. All NMF and KNN models are worse: knowing which users are strict and which movies are popular is worth more than these models learn without biases.

### Are the differences larger than the variation between folds?

The CV std of about 0.008 mostly shows that some folds are harder than others for every model. All models use the same folds, so the fair comparison is the difference inside each fold. All pairs are in [fold_comparison.csv](fold_comparison.csv).

| Comparison (first vs. second) | Mean difference | Std of difference | Folds where it was better | p-value | Conclusion |
|---|---|---|---|---|---|
| Best SVD vs. second place (SVD 100 factors, 20 epochs) | 0.0213 | 0.0011 | 5 of 5 | < 0.001 | Clear |
| Best SVD vs. baseline | 0.0240 | 0.0013 | 5 of 5 | < 0.001 | Clear |
| SVD 100 vs. 50 factors (20 epochs) | 0.0001 | 0.0011 | 3 of 5 | 0.83 | **Not conclusive** |
| SVD 50 factors vs. baseline | 0.0025 | 0.0011 | 5 of 5 | 0.007 | Small but consistent |
| KNN item-based vs. user-based | 0.0030 | 0.0069 | 2 of 5 | 0.39 | **Not conclusive** |

First place is clear, but the order of second and third place is not. The p-values (paired t-test) are only a guide: the folds share training data, so they are not independent, and many pairs were compared.

### Error, training time and model size

![Error against training time and model size](figures/tradeoff.png)

- The best model trains in about 1 second and takes 4.1 MB, so its higher accuracy costs almost nothing here.
- The baseline trains in under 0.1 seconds and takes 2.2 MB. It is a good fallback.
- KNN trains quickly but stores a similarity matrix, which grows with the square of the number of users or movies. The item-based model is the largest.
- Times were measured once on a laptop, so only large differences are meaningful. Prediction time was not measured.

## 4. Recommendation

Use SVD with 100 factors, 50 epochs, learning rate 0.005 and regularization 0.1. The weekly DAG trains this configuration, together with the best NMF and KNN configurations.

## 5. Limitations

- Only 12 configurations were tested. The best SVD has the highest regularization in the list, so an even higher value could be better.
- SVD was tuned with 4 configurations and NMF with 3, so the comparison between model types is not complete. KNN variants with biases, such as `KNNBaseline`, were not tested.
- The split is random, not by time. In real use a model predicts future ratings, which is harder.
- One split and one seed were used, so the variation caused by the random start of SVD and NMF is unknown.
- RMSE measures rating errors, not the quality of a recommendation list.
- For unknown users and movies, the model falls back to average ratings.

## 6. Screenshots

All screenshots show the MLflow and Airflow servers of `docker-compose.yml`. The first one lists 18 runs: the 12 experiments, and 6 runs from two DAG runs.

**All runs, sorted by CV RMSE**
![MLflow runs](screenshots/01_mlflow_runs.png)

**Comparison of the six best experiments**
![MLflow comparison](screenshots/02_mlflow_compare.png)

**Best run: tags, parameters and metrics**
![MLflow run](screenshots/03_mlflow_run_overview.png)

**Best run: artifacts**
![MLflow artifacts](screenshots/04_mlflow_run_artifacts.png)

**Model registry with the alias `champion`**
![MLflow registry](screenshots/05_mlflow_registry.png)

**DAG with its weekly schedule**
![Airflow schedule](screenshots/06_airflow_schedule.png)

**Successful DAG run**
![Successful DAG run](screenshots/07_airflow_dag_success.png)

**Invalid data: the DAG stops at `validate`, and nothing is trained**
![DAG run with invalid data](screenshots/08_airflow_bad_data_stops.png)
