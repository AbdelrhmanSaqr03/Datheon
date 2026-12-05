# Machine Learning Projects

Two supervised learning projects built with Python and Scikit-Learn: a multi-class classification benchmark and a regression comparison with regularization.

| Project | Task | Models | Best test result |
|---------|------|--------|------------------|
| [Iris Classification Benchmark](#1-iris-classification-benchmark) | Multi-class classification | Logistic Regression, Decision Tree | Accuracy 96.7% (hold-out), 96.0% (5-fold CV) |
| [California Housing Price Prediction](#2-california-housing-price-prediction) | Regression | OLS, Ridge, Lasso | R² 0.696, RMSE $63,955 |

**Stack:** Python, Pandas, NumPy, Scikit-Learn, SciPy, Seaborn, Matplotlib

---

## 1. Iris Classification Benchmark

Benchmarks **Logistic Regression** against a **Decision Tree** (`max_depth=3`) on the Iris dataset (150 samples, 4 features, 3 balanced classes).

**Approach**
- Data quality checks, pairplot, and correlation analysis.
- Stratified 80/20 split, then `StandardScaler` fitted on the training set only.
- Evaluation with accuracy and macro precision, recall, and F1-score, plus confusion matrices.
- Decision boundaries on `petal_length` and `petal_width`.
- 5-fold stratified cross-validation using `Pipeline` objects (no leakage).

**Results**

| Model | Hold-out Accuracy (n=30) | Hold-out F1 (macro) | CV Accuracy (5-fold) |
|-------|-------------------------:|--------------------:|---------------------:|
| Logistic Regression | 0.9333 | 0.9333 | 0.9533 ± 0.0452 |
| Decision Tree | 0.9667 | 0.9666 | 0.9600 ± 0.0249 |

**Key findings**
- Setosa is linearly separable; all errors occur between versicolor and virginica.
- `petal_length` and `petal_width` alone reproduce the full four-feature accuracy.
- The hold-out gap between the models equals a single test sample. Cross-validation shows no significant difference, with the Decision Tree slightly more stable across folds.

**Limitations:** small dataset, one duplicated row kept as in the standard benchmark, and `max_depth` fixed rather than tuned.

---

## 2. California Housing Price Prediction

Predicts district-level median house values and compares **OLS**, **Ridge (L2)**, and **Lasso (L1)** on 20,640 districts (8 numeric features, 1 categorical feature).

**Approach**
- Preprocessing pipeline fitted on training data only: median imputation, 1st/99th percentile clipping, `StandardScaler`, one-hot encoding.
- Engineered ratio and interaction features (`rooms_per_household`, `bedrooms_per_room`, income interactions).
- Multicollinearity diagnosis with VIF; an uncentered `latitude × longitude` interaction (VIF ≈ 6,125) was removed.
- `GridSearchCV` (5-fold) over `alpha` with the preprocessor inside the pipeline; Lasso also evaluated with the one-standard-error rule.
- Predicted vs. actual and residual analysis.

**Results (test set, 4,128 districts)**

| Model | RMSE | MAE | R² | Active features |
|-------|-----:|----:|---:|----------------:|
| OLS | $63,956 | $46,334 | 0.6958 | 17 |
| Ridge | $63,955 | $46,334 | 0.6958 | 17 |
| Lasso | $63,956 | $46,334 | 0.6958 | 17 |
| Lasso (1-SE rule) | $64,143 | $46,335 | 0.6940 | 12 |

**Key findings**
- All four models perform almost identically. With 16,512 training rows and 17 features, coefficient variance is already low, so tuning selected near-zero penalties.
- Regularization improved interpretability, not accuracy: the Lasso 1-SE model removed 5 redundant features and replaced contradictory district-size coefficients with consistently positive ones, at a cost of 0.3% RMSE.
- The accuracy ceiling is structural: residuals are right-skewed and curved against predictions, and the 5.4% of districts capped at $500,001 account for about 23% of the total squared error.

**Limitations:** the target is capped at $500,001; the models are linear (next steps: log-transform the target, distance-to-city features, tree-based models); the `ISLAND` category has only 5 rows.

---

## Practices Used in Both Projects

- Split first, then fit every preprocessing step on the training data only to prevent data leakage.
- Use `Pipeline` inside cross-validation so each fold learns its own preprocessing.
- Stratify splits to keep class or category proportions stable.
- Report variability (standard deviation or standard error), not only point estimates, before declaring one model better.

## Repository Structure

```
.
├── iris-classification-benchmark/
│   ├── iris_classification_benchmark.ipynb
│   ├── iris.csv
│   └── README.md
├── california-housing-regression/
│   ├── california_housing_regression_benchmark.ipynb
│   ├── housing.csv
│   └── README.md
└── README.md
```

## How to Run

Open either notebook in Google Colab, upload its CSV file to the session (`/content/`), and run all cells from top to bottom.
