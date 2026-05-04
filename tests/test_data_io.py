from __future__ import annotations

import pandas as pd
import pytest

from src.data_io import infer_target_column


def test_infer_target_prefers_survived():
    train = pd.DataFrame({"a": [1], "Survived": [0], "extra": [1]})
    test = pd.DataFrame({"a": [1], "extra": [1]})
    assert infer_target_column(train, test) == "Survived"


def test_infer_target_single_candidate():
    train = pd.DataFrame({"x": [1], "only_train": [2]})
    test = pd.DataFrame({"x": [1]})
    assert infer_target_column(train, test) == "only_train"


def test_infer_target_ambiguous_raises():
    train = pd.DataFrame({"x": [1], "y_col": [1], "z_col": [2]})
    test = pd.DataFrame({"x": [1]})
    with pytest.raises(ValueError, match="Multiple possible target"):
        infer_target_column(train, test)


def test_infer_target_none_raises():
    train = pd.DataFrame({"x": [1]})
    test = pd.DataFrame({"x": [1]})
    with pytest.raises(ValueError, match="identical columns"):
        infer_target_column(train, test)
