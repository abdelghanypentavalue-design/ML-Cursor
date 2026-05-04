-- Schema used by this project
CREATE SCHEMA IF NOT EXISTS ml;

-- Raw datasets stored "as-is" (column types inferred on load).
-- These tables are recreated on each run via pandas.to_sql(if_exists='replace').
-- You can convert them to a strict schema if you want stronger contracts.
-- Table names:
--   ml.titanic_train_raw
--   ml.titanic_test_raw

-- Model results table (explicit schema)
CREATE TABLE IF NOT EXISTS ml.model_results (
  run_id         VARCHAR(64)   NOT NULL,
  model_name     VARCHAR(128)  NOT NULL,
  is_best        BOOLEAN       NOT NULL,
  cv_f1          DOUBLE PRECISION NOT NULL,
  test_accuracy  DOUBLE PRECISION NOT NULL,
  test_precision DOUBLE PRECISION NOT NULL,
  test_recall    DOUBLE PRECISION NOT NULL,
  test_f1        DOUBLE PRECISION NOT NULL,
  best_params    JSON          NOT NULL,
  notes          TEXT          NULL,
  created_at     TIMESTAMPTZ   NOT NULL
);

-- Optional: predictions table (recreated on each run via pandas.to_sql)
-- Table name:
--   ml.titanic_test_with_predictions

-- Suggested index for faster reporting queries
CREATE INDEX IF NOT EXISTS idx_model_results_run_id ON ml.model_results(run_id);
