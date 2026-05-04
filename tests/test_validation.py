from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation import validate_train_test


def test_validate_train_test_basic():
    train = pd.DataFrame({"PassengerId": [1, 2], "Survived": [0, 1], "Age": [20.0, np.nan]})
    test = pd.DataFrame({"PassengerId": [3], "Age": [30.0]})
    s = validate_train_test(train, test, target_col="Survived")
    assert s.train_shape == (2, 3)
    assert s.test_shape == (1, 2)
    assert s.target == "Survived"


def test_validate_target_must_exist_in_train():
    train = pd.DataFrame({"x": [1]})
    test = pd.DataFrame({"x": [2]})
    with pytest.raises(ValueError, match="not found in train"):
        validate_train_test(train, test, target_col="Survived")


def test_validate_target_must_not_be_in_test():
    train = pd.DataFrame({"Survived": [0], "x": [1]})
    test = pd.DataFrame({"Survived": [0], "x": [2]})
    with pytest.raises(ValueError, match="leakage"):
        validate_train_test(train, test, target_col="Survived")
