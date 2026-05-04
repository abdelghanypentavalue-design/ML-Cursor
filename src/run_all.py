from __future__ import annotations

import argparse
import logging
import sys
import uuid
from datetime import datetime, timezone

import joblib
from sklearn.base import clone
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from src.config import get_settings
from src.data_io import infer_target_column, load_csv
from src.db import ModelResult, get_engine, insert_model_results, read_dataframe, write_dataframe
from src.download_data import ensure_raw_data
from src.eda import plot_correlation_heatmap, plot_distributions, plot_feature_vs_target, plot_missingness
from src.modeling import TrainConfig, tune_and_evaluate_models
from src.paths import ARTIFACTS_DIR, FIGURES_DIR, RAW_DIR, REPORTS_DIR
from src.reporting import write_final_report
from src.validation import validate_train_test
from src.viz import save_confusion_matrix, save_model_comparison_bar


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Titanic ML pipeline: download → validate → EDA → train → PostgreSQL → report.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Use existing CSVs under data/raw instead of downloading from Google Drive.",
    )
    parser.add_argument(
        "--require-db",
        action="store_true",
        help="Exit with status 1 if PostgreSQL is unreachable (same as PG_REQUIRED=true).",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    log = logging.getLogger("run_all")

    settings = get_settings()
    require_db = settings.require_db or args.require_db

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]

    paths = ensure_raw_data(skip_download=args.skip_download)
    train_path, test_path = paths["train"], paths["test"]

    train_raw = load_csv(str(train_path))
    test_raw = load_csv(str(test_path))

    target = infer_target_column(train_raw, test_raw)
    summary = validate_train_test(train_raw, test_raw, target_col=target)
    summary_dict = summary.__dict__

    engine = None
    try:
        engine = get_engine(settings)
        _ = read_dataframe(engine, "SELECT 1 AS ok;")
    except Exception as e:  # noqa: BLE001
        engine = None
        err = repr(e)
        if require_db:
            log.error("PostgreSQL required but unreachable: %s", err)
            sys.exit(1)
        log.warning("PostgreSQL unreachable; DB steps skipped. Reason: %s", err)
        log.info(
            "To enable PostgreSQL: start Docker Desktop, run `docker compose up -d`, "
            "or set PGHOST/PGUSER/PGPASSWORD to a hosted instance. Set PG_REQUIRED=true in production.",
        )

    if engine is not None:
        write_dataframe(engine, train_raw, "titanic_train_raw", if_exists="replace")
        write_dataframe(engine, test_raw, "titanic_test_raw", if_exists="replace")
        train_df = read_dataframe(engine, "SELECT * FROM ml.titanic_train_raw;")
        test_df = read_dataframe(engine, "SELECT * FROM ml.titanic_test_raw;")
    else:
        train_df, test_df = train_raw, test_raw

    plot_missingness(train_df, FIGURES_DIR / "missing_train.png", "Missingness (train)")
    plot_missingness(test_df, FIGURES_DIR / "missing_test.png", "Missingness (test)")
    plot_distributions(train_df.drop(columns=[target], errors="ignore"), FIGURES_DIR / "distributions")
    plot_feature_vs_target(train_df, target=target, out_dir=FIGURES_DIR / "feature_vs_target")
    plot_correlation_heatmap(
        train_df.drop(columns=[target], errors="ignore"), FIGURES_DIR / "corr_heatmap.png", "Correlation heatmap (train)"
    )

    X = train_df.drop(columns=[target])
    y = train_df[target]

    cfg = TrainConfig(random_seed=settings.random_seed, use_smote=False)
    results_df, best_row = tune_and_evaluate_models(X, y, cfg)

    X_train, X_hold, y_train, y_hold = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.random_seed, stratify=y
    )
    viz_model = clone(best_row["best_estimator"])
    viz_model.fit(X_train, y_train)
    y_pred = viz_model.predict(X_hold)
    save_confusion_matrix(
        y_hold, y_pred, FIGURES_DIR / "confusion_best.png", f"Confusion Matrix: {best_row['model_name']}"
    )
    save_model_comparison_bar(results_df, FIGURES_DIR / "model_comparison_f1.png")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACTS_DIR / "best_model_pipeline.joblib"
    production_model = clone(best_row["best_estimator"])
    production_model.fit(X, y)
    joblib.dump(production_model, model_path)

    model_results: list[ModelResult] = []
    for _, r in results_df.iterrows():
        model_results.append(
            ModelResult(
                run_id=run_id,
                model_name=str(r["model_name"]),
                is_best=bool(r["model_name"] == best_row["model_name"]),
                cv_f1=float(r["cv_best_f1"]),
                test_accuracy=float(r["test_accuracy"]),
                test_precision=float(r["test_precision"]),
                test_recall=float(r["test_recall"]),
                test_f1=float(r["test_f1"]),
                best_params=dict(r["best_params"]),
            )
        )
    if engine is not None:
        insert_model_results(engine, model_results)

    preds = production_model.predict(test_df)
    pred_df = test_df.copy()
    pred_df[f"{target}_pred"] = preds
    if engine is not None:
        write_dataframe(engine, pred_df, "titanic_test_with_predictions", if_exists="replace")
    pred_df.to_csv(ARTIFACTS_DIR / "test_predictions.csv", index=False)

    eda_notes = [
        "Missing values are present in multiple columns; imputation is required to avoid dropping large portions of data.",
        "Categorical variables (e.g., sex/embarkation) show strong separation for survival in typical Titanic data; one-hot encoding is appropriate.",
        "Non-linear models often capture interactions (e.g., class × sex × age) better than linear baselines, but may trade off interpretability.",
    ]
    risks = [
        "Hold-out evaluation depends on a single split; metrics can vary. Cross-validation reduces (but doesn’t eliminate) this risk.",
        "Small dataset size can lead to variance and overfitting, especially for flexible models.",
        "Some engineered features may not generalize if the data distribution changes (e.g., ticket formatting).",
    ]
    recommendations = [
        "Track metrics across multiple runs in PostgreSQL and monitor drift if deployed.",
        "Calibrate decision thresholds if the business cost of false positives/negatives is asymmetric.",
        "If class imbalance is material, consider SMOTE or cost-sensitive learning and compare via CV.",
    ]
    write_final_report(
        REPORTS_DIR / "final_report.md",
        validation_summary=summary_dict,
        eda_notes=eda_notes,
        results_df=results_df,
        best_model_row=best_row,
        risks=risks,
        recommendations=recommendations,
    )

    log.info("Run complete.")
    log.info("Data: %s", RAW_DIR)
    log.info("Figures: %s", FIGURES_DIR)
    log.info("Artifacts: %s", ARTIFACTS_DIR)
    log.info("Report: %s", REPORTS_DIR / "final_report.md")
    log.info("Best model: %s", best_row["model_name"])
    log.info("Test F1 (holdout during tuning): %s", best_row["test_f1"])
    log.info("Classification report (best candidate on visualization holdout):\n%s", classification_report(y_hold, y_pred, zero_division=0))


if __name__ == "__main__":
    main()
