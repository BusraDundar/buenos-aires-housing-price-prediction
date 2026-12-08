# Buenos Aires Apartment Price Prediction (Supervised ML)

An end-to-end supervised machine learning project predicting apartment sale prices in Capital Federal, Buenos Aires. Built with modular Python pipelines, feature engineering, L1/L2 regularization (`RidgeCV`, `LassoCV`), and residual diagnostics to prevent data leakage and evaluate generalization performance.

## Project Overview
- **Goal:** Predict apartment prices (`price_aprox_usd`) using indoor surface area, geographic coordinates, and neighborhood indicators.
- **Dataset:** 5 multi-year real estate listing files (`43,029` raw rows, `16` columns), filtered down to `6,247` homogeneous Capital Federal apartment listings under `$400,000`.
- **Key Focus Areas:** Leakage-free `scikit-learn` pipelines, multicollinearity resolution, quantile-based outlier handling, and bias-variance trade-off analysis.

## Repository Structure
```text
buenos-aires-housing-price-prediction/
├── data/                   # Raw multi-year CSV datasets (excluded or sample)
├── wrangle.py              # Modular data ingestion, cleaning, and feature extraction
├── model_pipeline.py       # Train/test split, model training, evaluation, and feature importance
├── notebooks/              # Exploratory analysis, residual plots, and hyperparameter curves
└── README.md               # Project documentation
```

## Data Cleaning & Feature Engineering (`wrangle.py`)
1. **Market Segmentation:** Filtered exclusively to `Capital Federal`, `apartment` listings, and prices `< $400,000` to avoid mixing distinct suburban and luxury pricing dynamics.
2. **Adaptive Outlier Removal:** Applied `10th–90th` percentile bounds on `surface_covered_in_m2` to prevent extreme listings from distorting Ordinary Least Squares (OLS) slopes.
3. **String Feature Extraction:** Parsed `lat-lon` into floating-point `lat` and `lon` features and extracted `neighborhood` from hierarchical location strings.
4. **Leakage & Redundancy Prevention:**
   - Dropped columns with `>50%` missing values (`floor`, `expenses`, `rooms`).
   - Removed target-derived columns (`price_usd_per_m2`, `price_per_m2`, `price_aprox_local_currency`) to prevent data leakage.
   - Dropped `surface_total_in_m2` to resolve multicollinearity with `surface_covered_in_m2`.

## Modeling & Pipeline Architecture (`model_pipeline.py`)
All multivariate models are encapsulated inside a `scikit-learn` pipeline (`OneHotEncoder(use_cat_names=True)` → `StandardScaler()` → `Estimator`) fitted strictly on the 80% training split (`random_state=42`):
- **Mean Baseline:** Constant predictor returning the training set mean (`~$134,636`), establishing the minimum performance floor (`Baseline MAE: ~$44,516`).
- **Univariate Linear Regression:** Uses only `surface_covered_in_m2` (`Test MAE: ~$30,177`, `Test RMSE: ~$41,814`, `Test R²: 0.472`).
- **Multivariate OLS, RidgeCV (L2), and LassoCV (L1):** Incorporates size, coordinates, and `50+` one-hot encoded neighborhoods, substantially reducing prediction error compared to both the baseline and single-feature models.

## Key Insights & Limitations
- **Model Selection & Interpretability:** Because the dataset has a tall shape (`~5,000` training rows vs. `~53` encoded features), OLS, Ridge, and Lasso achieve nearly identical Test RMSE scores. **Lasso** is recommended for deployment because L1 regularization zeroes out weak neighborhood indicators, producing a sparse, interpretable model for business stakeholders.
- **Heteroscedasticity in Residuals:** Residual plots exhibit a funnel shape at higher price tiers. While the model is reliable for mid-market apartments, prediction variance widens for luxury units due to unobserved attributes (building age, floor level, terrace, or panoramic views). Future iterations can address this via log-target transformation (`np.log1p(price)`) or tree-based ensembles.

## Tech Stack
- **Language:** Python 3
- **Data Manipulation:** `pandas`, `numpy`
- **Machine Learning & Encoding:** `scikit-learn`, `category_encoders`
- **Visualization:** `matplotlib`, `seaborn`, `missingno`

## How to Run
```bash
git clone https://github.com/BusraDundar/buenos-aires-housing-price-prediction.git
cd buenos-aires-housing-price-prediction
pip install pandas numpy scikit-learn category_encoders matplotlib seaborn
python model_pipeline.py
```
