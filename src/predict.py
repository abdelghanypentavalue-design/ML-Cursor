from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd

from src.paths import ARTIFACTS_DIR


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger("predict")

    parser = argparse.ArgumentParser(description="Batch predict using the saved best pipeline.")
    parser.add_argument("--input_csv", required=True, help="Path to a CSV with raw input rows.")
    parser.add_argument(
        "--model_path",
        default=str(ARTIFACTS_DIR / "best_model_pipeline.joblib"),
        help="Path to a saved sklearn pipeline (.joblib).",
    )
    parser.add_argument("--output_csv", default="predictions.csv", help="Output CSV path.")
    args = parser.parse_args()

    model_p = Path(args.model_path)
    input_p = Path(args.input_csv)
    if not model_p.is_file():
        log.error("Model file not found: %s", model_p.resolve())
        sys.exit(1)
    if not input_p.is_file():
        log.error("Input CSV not found: %s", input_p.resolve())
        sys.exit(1)

    model = joblib.load(model_p)
    df = pd.read_csv(input_p)
    preds = model.predict(df)
    out = df.copy()
    out["prediction"] = preds
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    log.info("Wrote predictions to: %s", out_path.resolve())


if __name__ == "__main__":
    main()
