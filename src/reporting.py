from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def write_final_report(
    out_path: Path,
    validation_summary: dict[str, Any],
    eda_notes: list[str],
    results_df: pd.DataFrame,
    best_model_row: dict[str, Any],
    risks: list[str],
    recommendations: list[str],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results_small = results_df.drop(columns=["best_estimator"], errors="ignore").copy()
    results_small["best_params"] = results_small["best_params"].map(lambda x: json.dumps(x, default=str, sort_keys=True))
    best_params_str = json.dumps(best_model_row["best_params"], default=str, sort_keys=True)

    lines: list[str] = []
    lines += [
        "## 1. Executive Summary",
        "We built an end-to-end, leakage-safe ML pipeline to predict Titanic passenger survival. "
        "Multiple models were tuned with cross-validation and evaluated on a held-out test split. "
        "Results, the selected best model, and metrics were designed to be stored in PostgreSQL for auditability.",
        "",
        "## 2. Problem Definition",
        "**Goal**: Predict passenger survival (binary classification) from tabular passenger attributes.",
        "**Success metrics**: F1-score (primary), plus accuracy/precision/recall for a balanced view.",
        "",
        "## 3. Dataset Overview",
        f"- **Train shape**: {validation_summary['train_shape']}",
        f"- **Test shape**: {validation_summary['test_shape']}",
        f"- **Target column**: `{validation_summary['target']}`",
        f"- **Duplicates (train/test)**: {validation_summary['duplicate_rows_train']} / {validation_summary['duplicate_rows_test']}",
        f"- **Top missing columns (train)**: {list(validation_summary['missing_train'].items())[:5]}",
        "",
        "## 4. EDA Insights (selected)",
    ]
    lines += [f"- {n}" for n in eda_notes]
    lines += [
        "",
        "## 5. Preprocessing Steps",
        "- **Feature engineering**: family size, alone flag, title extraction, cabin-known, ticket group size (fit on train only).",
        "- **Missing values**: median imputation for numeric, most-frequent for categorical (fit on train only).",
        "- **Encoding**: one-hot encoding for categoricals with `handle_unknown='ignore'`.",
        "- **Scaling**: standard scaling for numeric features (important for SVM / Logistic Regression).",
        "",
        "## 6. Models Used",
        "Logistic Regression, Decision Tree, Random Forest, SVM (RBF), Gradient Boosting, and (if installed) XGBoost.",
        "",
        "## 6.1 PostgreSQL Integration (design)",
        "- **Why PostgreSQL**: reliable relational storage for raw inputs + model runs; enables auditing, reproducibility, and downstream BI/monitoring.",
        "- **Schema**: all tables live under schema `ml` (see `sql/schema.sql`).",
        "- **Raw data tables**: `ml.titanic_train_raw`, `ml.titanic_test_raw` store the CSVs as-is for traceability.",
        "- **Results table**: `ml.model_results` stores (run_id, model_name, metrics, best_params, timestamp) so you can compare runs over time.",
        "- **Predictions table (optional)**: `ml.titanic_test_with_predictions` stores model outputs for batch scoring workflows.",
        "",
        "## 7. Evaluation Results (held-out test split)",
        f"Best model: **{best_model_row['model_name']}**",
        f"- CV best F1: {best_model_row['cv_best_f1']:.4f}",
        f"- Test Accuracy: {best_model_row['test_accuracy']:.4f}",
        f"- Test Precision: {best_model_row['test_precision']:.4f}",
        f"- Test Recall: {best_model_row['test_recall']:.4f}",
        f"- Test F1: {best_model_row['test_f1']:.4f}",
        "",
        "Best hyperparameters:",
        f"`{best_params_str}`",
        "",
        "## 8. Model Comparison",
        results_small.to_markdown(index=False),
        "",
        "## 9. Best Model Selection",
        "We selected the best model by **held-out F1-score**, using cross-validation during tuning to reduce overfitting risk.",
        "",
        "## 10. Risks & Limitations",
    ]
    lines += [f"- {r}" for r in risks]
    lines += [
        "",
        "## 11. Recommendations",
    ]
    lines += [f"- {r}" for r in recommendations]
    lines += [
        "",
        "## 12. Final Conclusion",
        "The saved pipeline artifact is refit on the **entire training set** after model selection so batch scoring uses all training signal. "
        "Preprocessing remains leakage-safe (transformers fit only on training data in each CV fold or on the full training frame for the final artifact). "
        "PostgreSQL storage enables traceability of inputs and performance over time when the database is available.",
        "",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")
