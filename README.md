# NYC Airbnb Review Activity Predictor

Predicts how many reviews per month an Airbnb listing gets, a proxy for how popular and active it is, using the 2019 NYC Airbnb dataset (~49K listings). Built as an open-ended applied ML project in UBC's CPSC 330.

## Results

Evaluation metric: **R²**, so results are easy to compare across models.

| Model | Cross-validation R² |
|---|---|
| Dummy regressor (baseline) | 0.000 |
| Ridge (tuned α) | 0.415 |
| k-nearest neighbours (tuned) | 0.481 |
| Decision tree (tuned) | 0.635 |
| **Random forest (tuned)** | **0.698** |

The tuned random forest scored **R² = 0.706 on the held-out test set**, consistent with its validation score, so it generalizes rather than overfitting.

## Approach

- **EDA:** found heavy right skew in the target (mean ≈ 2× median) and extreme price outliers (up to $10K), and that missing review data means a listing was never reviewed.
- **Feature engineering:** replaced the raw `last_review` date with `days_since_last_review`, a numeric signal of how active a listing is.
- **Preprocessing:** scikit-learn `ColumnTransformer` pipeline with median imputation + `StandardScaler` for numeric features and `OneHotEncoder` for categorical ones; dropped ID-like columns.
- **Model selection:** compared linear, distance-based and tree-based models with 5-fold cross-validation.
- **Tuning:** `GridSearchCV` for kNN, decision tree and ridge; `RandomizedSearchCV` for random forest.

## Run it

1. Download `AB_NYC_2019.csv` from Kaggle ("New York City Airbnb Open Data") into a `data/` folder.
2. Update the path at the top of the notebook, then run all cells.

**Stack:** Python, pandas, scikit-learn, matplotlib
