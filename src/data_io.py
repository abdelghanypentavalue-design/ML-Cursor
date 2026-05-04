from __future__ import annotations

import pandas as pd


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def infer_target_column(train_df: pd.DataFrame, test_df: pd.DataFrame) -> str:
    """
    Infer target column as a column present in train but not in test.
    If multiple candidates exist, prefer common classification names.
    """
    candidates = [c for c in train_df.columns if c not in test_df.columns]
    if not candidates:
        raise ValueError("Could not infer target column: train and test have identical columns.")
    preferred = ["Survived", "target", "Target", "label", "Label", "y"]
    for p in preferred:
        if p in candidates:
            return p
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"Multiple possible target columns inferred: {candidates}")
