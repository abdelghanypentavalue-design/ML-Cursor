from __future__ import annotations

from pathlib import Path

import gdown

from src.paths import RAW_DIR


TRAIN_FILE_ID = "15aoh3qzzD632MQ-5pYLkORpEGrwi8E1M"
TEST_FILE_ID = "1ikvRzgI2y_UIQPGtXitTKOdWtenWVDLQ"


def download_google_drive_file(file_id: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(url, str(output_path), quiet=False)
    return output_path


def download_all() -> dict[str, Path]:
    train_path = RAW_DIR / "titanic_train.csv"
    test_path = RAW_DIR / "titanic_test.csv"

    download_google_drive_file(TRAIN_FILE_ID, train_path)
    download_google_drive_file(TEST_FILE_ID, test_path)
    return {"train": train_path, "test": test_path}


def ensure_raw_data(*, skip_download: bool = False) -> dict[str, Path]:
    train_path = RAW_DIR / "titanic_train.csv"
    test_path = RAW_DIR / "titanic_test.csv"
    if skip_download:
        missing = [p for p in (train_path, test_path) if not p.exists()]
        if missing:
            paths = ", ".join(str(p) for p in missing)
            raise FileNotFoundError(
                f"Missing raw CSV(s): {paths}. Run without --skip-download or place train/test CSVs under {RAW_DIR}."
            )
        return {"train": train_path, "test": test_path}
    return download_all()
