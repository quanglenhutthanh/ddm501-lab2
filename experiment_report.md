# Experiment Report

<!-- results:start -->
Generated: 2026-12-29 20:22:48

### Summary

- Total experiments: 12
- Successful: 12
- Failed: 0

### Results (best RMSE first)

| # | Model | Parameters | RMSE | MAE | MAPE (%) | Coverage (%) |
|---|-------|------------|------|-----|----------|--------------|
| 1 | svd | n_factors=100, n_epochs=50, lr_all=0.005, reg_all=0.1 | 0.9141 | 0.7227 | 29.45 | 100.00 |
| 2 | svd | n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02 | 0.9348 | 0.7377 | 29.79 | 100.00 |
| 3 | svd | n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02 | 0.9352 | 0.7375 | 29.85 | 100.00 |
| 4 | nmf | n_factors=15, n_epochs=50 | 0.9594 | 0.7533 | 30.12 | 99.82 |
| 5 | svd | n_factors=150, n_epochs=30, lr_all=0.01, reg_all=0.02 | 0.9596 | 0.7535 | 30.18 | 100.00 |
| 6 | svd | n_factors=100, n_epochs=50, lr_all=0.005, reg_all=0.02 | 0.9667 | 0.7583 | 30.18 | 100.00 |
| 7 | knn | k=40, sim=msd, item-based | 0.9726 | 0.7681 | 31.60 | 99.82 |
| 8 | knn | k=40, sim=pearson, user-based | 1.0150 | 0.8037 | 33.08 | 99.71 |
| 9 | knn | k=40, sim=cosine, user-based | 1.0194 | 0.8038 | 33.91 | 99.82 |
| 10 | knn | k=20, sim=cosine, user-based | 1.0284 | 0.8099 | 34.33 | 99.82 |
| 11 | nmf | n_factors=50, n_epochs=50 | 1.0294 | 0.7851 | 34.38 | 99.82 |
| 12 | nmf | n_factors=100, n_epochs=50 | 1.1017 | 0.8394 | 37.37 | 99.82 |

### Best model

- Model: svd (n_factors=100, n_epochs=50, lr_all=0.005, reg_all=0.1)
- RMSE: 0.9141
- MAE: 0.7227
- Run ID: `c99bcb9c03e64a95843e32abdb23550b`
<!-- results:end -->

