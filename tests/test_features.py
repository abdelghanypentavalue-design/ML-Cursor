from __future__ import annotations

import pandas as pd

from src.features import FeatureEngineer, FeatureEngineeringConfig


def test_feature_engineer_family_and_title():
    X = pd.DataFrame(
        {
            "SibSp": [1, 0],
            "Parch": [1, 0],
            "Name": ["Doe, Mr. John", "Foo, Mrs. Jane (Miss)"],
            "Ticket": ["A", "A"],
            "Cabin": [None, "C123"],
        }
    )
    fe = FeatureEngineer(FeatureEngineeringConfig())
    out = fe.fit_transform(X)
    assert "FamilySize" in out.columns
    assert "Title" in out.columns
    assert "CabinKnown" in out.columns
    assert out["TicketGroupSize"].tolist() == [2, 2]
