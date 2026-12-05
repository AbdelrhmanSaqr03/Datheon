# California Housing Price Prediction: OLS vs. Ridge vs. Lasso

Predicts district-level median house values and compares **OLS**, **Ridge (L2)**, and **Lasso (L1)** regression. The pipeline covers median imputation, engineered ratio and interaction features, VIF-based multicollinearity diagnostics, `GridSearchCV` tuning, and residual analysis.

**Stack:** Python, Pandas, NumPy, Scikit-Learn, SciPy, Seaborn, Matplotlib

## Results

Test set (20% hold-out, 4,128 districts):

| Model | RMSE | MAE | R² | Active features |
|-------|-----:|----:|---:|----------------:|
| OLS | $63,956 | $46,334 | 0.6958 | 17 |
| Ridge | $63,955 | $46,334 | 0.6958 | 17 |
| Lasso | $63,956 | $46,334 | 0.6958 | 17 |
| Lasso (1-SE rule) | $64,143 | $46,335 | 0.6940 | 12 |

All four models perform almost identically. Regularization improved coefficient interpretability, not predictive accuracy.

![Model comparison](images/13_model_comparison.png)

## Approach

1. **Preprocessing pipeline** (fitted on training data only): median imputation, 1st/99th percentile clipping, `StandardScaler`, one-hot encoding with `drop="first"`.
2. **Feature engineering:** `rooms_per_household`, `bedrooms_per_room`, `population_per_household`, and two income interactions.
3. **Multicollinearity check:** VIF per feature. An uncentered `latitude × longitude` interaction (VIF ≈ 6,125) was removed.
4. **Tuning:** `GridSearchCV` with 5-fold CV over `alpha`, with the preprocessor inside the pipeline to avoid leakage. Lasso also uses the one-standard-error rule.
5. **Diagnostics:** predicted vs. actual and residual analysis.

## Visualizations

### Geography: location, price (color), population (size)
![Geographic view](images/03_geographic_view.png)

### Feature correlation matrix
![Correlation matrix](images/04_correlation_matrix.png)

### Variance Inflation Factor per feature
![VIF](images/05_vif_per_feature.png)

### Lasso coefficient path
![Lasso path](images/09_lasso_coefficient_path.png)

### Predicted vs. actual
![Predicted vs actual](images/10_predicted_vs_actual.png)

### Residual distributions
![Residual distributions](images/11_residual_distributions.png)

## Key Findings

- **Regularization did not improve accuracy.** With 16,512 training rows and 17 features, coefficient variance is already low, so `GridSearchCV` chose near-zero penalties and Ridge and Lasso reduce to OLS.
- **Regularization improved interpretability.** In OLS the correlated district-size features had contradictory signs (`households` +$21.6K, `total_bedrooms` -$5.9K). The Lasso 1-SE model removed 5 redundant features and made the remaining size coefficients consistently positive, at a cost of 0.3% RMSE.
- **The accuracy ceiling is structural.** Residuals are right-skewed and curved against predictions, 9 OLS predictions are negative, and the 5.4% of districts capped at $500,001 account for about 23% of the total squared error.

## Limitations

- The target is capped at $500,001, which censors the highest prices.
- The models are linear, so non-linear and geographic structure is only partly captured. Possible next steps: log-transform the target, add distance-to-city features, or try tree-based models.
- The `ISLAND` category has only 5 rows, so conclusions about it are unreliable.

## How to Run

1. Open `california_housing_regression_benchmark.ipynb` in Google Colab.
2. Upload `housing.csv` to the session (`/content/housing.csv`).
3. Run all cells from top to bottom.

## Repository Structure

```
.
├── california_housing_regression_benchmark.ipynb
├── housing.csv
├── images/
└── README.md
```
