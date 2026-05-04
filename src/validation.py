from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ValidationSummary:
    train_shape: tuple[int, int]
    test_shape: tuple[int, int]
    target: str
    train_dtypes: dict[str, str]
    test_dtypes: dict[str, str]
    missing_train: dict[str, int]
    missing_test: dict[str, int]
    duplicate_rows_train: int
    duplicate_rows_test: int
    target_distribution: dict[str, float] | None
    train_only_columns: list[str]
    test_only_columns: list[str]
    inconsistent_dtypes: list[str]
    invalid_value_flags: dict[str, int]


def _dtype_map(df: pd.DataFrame) -> dict[str, str]:
    return {c: str(t) for c, t in df.dtypes.items()}


def _missing_map(df: pd.DataFrame) -> dict[str, int]:
    return df.isna().sum().sort_values(ascending=False).to_dict()


def _invalid_values(df: pd.DataFrame) -> dict[str, int]:
    flags: dict[str, int] = {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            flags[f"{col}__nan_inf"] = int(np.isinf(s.to_numpy(dtype="float64", na_value=np.nan)).sum())
    for col in ["Age", "Fare", "SibSp", "Parch"]:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            flags[f"{col}__negative"] = int((df[col] < 0).sum())
    return {k: v for k, v in flags.items() if v > 0}


def validate_train_test(train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str) -> ValidationSummary:
    train_cols = set(train_df.columns)
    test_cols = set(test_df.columns)
    train_only = sorted(list(train_cols - test_cols))
    test_only = sorted(list(test_cols - train_cols))

    inconsistent_dtypes = []
    for c in sorted(list((train_cols & test_cols) - {target_col})):
        if str(train_df[c].dtype) != str(test_df[c].dtype):
            inconsistent_dtypes.append(c)

    if target_col not in train_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in train.")
    if target_col in test_df.columns:
        raise ValueError(f"Target column '{target_col}' unexpectedly exists in test (risk of leakage).")

    target_dist = None
    if pd.api.types.is_numeric_dtype(train_df[target_col]) or pd.api.types.is_bool_dtype(train_df[target_col]):
        vc = train_df[target_col].value_counts(dropna=False, normalize=True)
        target_dist = {str(k): float(v) for k, v in vc.items()}
    else:
        vc = train_df[target_col].astype("string").value_counts(dropna=False, normalize=True)
        target_dist = {str(k): float(v) for k, v in vc.items()}

    return ValidationSummary(
        train_shape=train_df.shape,
        test_shape=test_df.shape,
        target=target_col,
        train_dtypes=_dtype_map(train_df),
        test_dtypes=_dtype_map(test_df),
        missing_train=_missing_map(train_df),
        missing_test=_missing_map(test_df),
        duplicate_rows_train=int(train_df.duplicated().sum()),
        duplicate_rows_test=int(test_df.duplicated().sum()),
        target_distribution=target_dist,
        train_only_columns=train_only,
        test_only_columns=test_only,
        inconsistent_dtypes=inconsistent_dtypes,
        invalid_value_flags=_invalid_values(train_df.drop(columns=[target_col], errors="ignore")),
    )
