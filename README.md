## Titanic ML System (EDA → Training → PostgreSQL → Report)

This repository builds a complete, robust, production-style machine learning system for the Titanic survival classification problem.

### What you get
- **Data validation + EDA** with saved plots
- **Leakage-safe preprocessing** (fit on train only) using `sklearn` pipelines
- **Model training + tuning** across multiple algorithms
- **Evaluation + model comparison** (metrics, confusion matrices, charts)
- **PostgreSQL integration**: store raw data + store model results + optional predictions
- **Reproducible artifacts**: saved best model pipeline (`.joblib`) + results in DB

### Setup
1) Create and activate a virtual environment (recommended).

2) Install dependencies:

```bash
pip install -r requirements.txt
```

3) Start PostgreSQL locally (free) with Docker:

```bash
docker desktop start
docker compose up -d
```

4) Download data + run the full workflow:

```bash
python -m src.run_all
```

### Outputs
- `data/raw/`: downloaded CSVs
- `artifacts/`: saved best model pipeline and metrics
- `reports/figures/`: EDA + evaluation plots
- PostgreSQL tables under schema `ml`

### PostgreSQL schema
- DDL is in `sql/schema.sql`
- Tables created by the pipeline:
  - `ml.titanic_train_raw`, `ml.titanic_test_raw` (raw input)
  - `ml.model_results` (model metrics + params)
  - `ml.titanic_test_with_predictions` (optional predictions)

### Notes
- Connection settings live in `.env` (created from `.env.example`).
- The system avoids data leakage by fitting transformations only on training folds.

### Production checklist
- **Dependencies**: Install from pinned `requirements.txt` (and use a locked environment in prod).
- **Database**: Set `PG_REQUIRED=true` (or pass `--require-db`) so the job fails fast if PostgreSQL is down. `docker compose` mounts `sql/schema.sql` into Postgres on first startup (empty volume) so `ml` schema and `model_results` exist.
- **Runs**: Use `python -m src.run_all --skip-download` when raw CSVs are already in `data/raw` (CI or air-gapped runners). Use `-v` for debug logging.
- **Scoring**: `python -m src.predict --input_csv path/to.csv --model_path artifacts/best_model_pipeline.joblib --output_csv out.csv`
- **Artifact**: `best_model_pipeline.joblib` is fit on **all** training rows after hyperparameter selection; holdout metrics in the report still come from the tuning split.
- **Tests**: `pytest` (see `tests/`).
