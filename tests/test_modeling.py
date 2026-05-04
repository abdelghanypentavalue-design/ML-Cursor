from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline

from src.modeling import TrainConfig, build_preprocessor, candidate_models


def test_build_preprocessor_fits():
    X = pd.DataFrame({"n": [1.0, 2.0, None], "c": ["a", "b", "a"]})
    prep = build_preprocessor(X)
    pipe = Pipeline([("prep", prep)])
    pipe.fit(X, pd.Series([0, 1, 0]))
    transformed = pipe.transform(X)
    assert transformed.shape[0] == 3


def test_candidate_models_nonempty():
    cfg = TrainConfig()
    models = candidate_models(cfg)
    names = [m[0] for m in models]
    assert "LogisticRegression" in names
    assert "RandomForest" in names
