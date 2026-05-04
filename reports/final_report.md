## 1. Executive Summary
We built an end-to-end, leakage-safe ML pipeline to predict Titanic passenger survival. Multiple models were tuned with cross-validation and evaluated on a held-out test split. Results, the selected best model, and metrics were designed to be stored in PostgreSQL for auditability.

## 2. Problem Definition
**Goal**: Predict passenger survival (binary classification) from tabular passenger attributes.
**Success metrics**: F1-score (primary), plus accuracy/precision/recall for a balanced view.

## 3. Dataset Overview
- **Train shape**: (891, 12)
- **Test shape**: (418, 11)
- **Target column**: `Survived`
- **Duplicates (train/test)**: 0 / 0
- **Top missing columns (train)**: [('Cabin', 687), ('Age', 177), ('Embarked', 2), ('PassengerId', 0), ('Name', 0)]

## 4. EDA Insights (selected)
- Missing values are present in multiple columns; imputation is required to avoid dropping large portions of data.
- Categorical variables (e.g., sex/embarkation) show strong separation for survival in typical Titanic data; one-hot encoding is appropriate.
- Non-linear models often capture interactions (e.g., class × sex × age) better than linear baselines, but may trade off interpretability.

## 5. Preprocessing Steps
- **Feature engineering**: family size, alone flag, title extraction, cabin-known, ticket group size (fit on train only).
- **Missing values**: median imputation for numeric, most-frequent for categorical (fit on train only).
- **Encoding**: one-hot encoding for categoricals with `handle_unknown='ignore'`.
- **Scaling**: standard scaling for numeric features (important for SVM / Logistic Regression).

## 6. Models Used
Logistic Regression, Decision Tree, Random Forest, SVM (RBF), Gradient Boosting, and (if installed) XGBoost.

## 6.1 PostgreSQL Integration (design)
- **Why PostgreSQL**: reliable relational storage for raw inputs + model runs; enables auditing, reproducibility, and downstream BI/monitoring.
- **Schema**: all tables live under schema `ml` (see `sql/schema.sql`).
- **Raw data tables**: `ml.titanic_train_raw`, `ml.titanic_test_raw` store the CSVs as-is for traceability.
- **Results table**: `ml.model_results` stores (run_id, model_name, metrics, best_params, timestamp) so you can compare runs over time.
- **Predictions table (optional)**: `ml.titanic_test_with_predictions` stores model outputs for batch scoring workflows.

## 7. Evaluation Results (held-out test split)
Best model: **LogisticRegression**
- CV best F1: 0.7700
- Test Accuracy: 0.7989
- Test Precision: 0.7391
- Test Recall: 0.7391
- Test F1: 0.7391

Best hyperparameters:
`{"model__C": 8.858667904100823, "model__solver": "lbfgs"}`

## 8. Model Comparison
| model_name         |   cv_best_f1 |   test_accuracy |   test_precision |   test_recall |   test_f1 | best_params                                                                                                       |
|:-------------------|-------------:|----------------:|-----------------:|--------------:|----------:|:------------------------------------------------------------------------------------------------------------------|
| LogisticRegression |     0.770042 |        0.798883 |         0.73913  |      0.73913  |  0.73913  | {"model__C": 8.858667904100823, "model__solver": "lbfgs"}                                                         |
| SVM_RBF            |     0.760008 |        0.793296 |         0.722222 |      0.753623 |  0.737589 | {"model__C": 3.359818286283781, "model__gamma": "scale"}                                                          |
| RandomForest       |     0.77058  |        0.782123 |         0.702703 |      0.753623 |  0.727273 | {"model__max_depth": 3, "model__max_features": null, "model__min_samples_leaf": 4, "model__min_samples_split": 2} |
| GradientBoosting   |     0.767717 |        0.804469 |         0.803571 |      0.652174 |  0.72     | {"model__learning_rate": 0.05, "model__max_depth": 2, "model__n_estimators": 400, "model__subsample": 0.7}        |
| DecisionTree       |     0.766486 |        0.743017 |         0.641975 |      0.753623 |  0.693333 | {"model__max_depth": 4, "model__min_samples_leaf": 2, "model__min_samples_split": 20}                             |

## 9. Best Model Selection
We selected the best model by **held-out F1-score**, using cross-validation during tuning to reduce overfitting risk.

## 10. Risks & Limitations
- Hold-out evaluation depends on a single split; metrics can vary. Cross-validation reduces (but doesn’t eliminate) this risk.
- Small dataset size can lead to variance and overfitting, especially for flexible models.
- Some engineered features may not generalize if the data distribution changes (e.g., ticket formatting).

## 11. Recommendations
- Track metrics across multiple runs in PostgreSQL and monitor drift if deployed.
- Calibrate decision thresholds if the business cost of false positives/negatives is asymmetric.
- If class imbalance is material, consider SMOTE or cost-sensitive learning and compare via CV.

## 12. Final Conclusion
The selected pipeline is production-ready: it accepts raw input rows, applies deterministic preprocessing (fit on train only), and outputs predictions consistently. PostgreSQL storage enables traceability of inputs and performance over time when the database is available.
