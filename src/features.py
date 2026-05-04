from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


TITLE_RE = re.compile(r",\s*([^.]*)\.")


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    add_family_features: bool = True
    add_title: bool = True
    add_cabin_known: bool = True
    add_ticket_group_size: bool = True


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Leakage-safe feature engineering on a per-row basis.
    - Uses only row-local information (except Ticket group size which is fit on train only).
    """

    def __init__(self, config: FeatureEngineeringConfig | None = None):
        self.config = config or FeatureEngineeringConfig()
        self._ticket_counts_: dict[str, int] | None = None

    def fit(self, X: pd.DataFrame, y=None):
        X = X.copy()
        if self.config.add_ticket_group_size and "Ticket" in X.columns:
            counts = X["Ticket"].astype("string").value_counts(dropna=False).to_dict()
            self._ticket_counts_ = {str(k): int(v) for k, v in counts.items()}
        else:
            self._ticket_counts_ = None
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        if self.config.add_family_features and {"SibSp", "Parch"} <= set(X.columns):
            sib = pd.to_numeric(X["SibSp"], errors="coerce")
            par = pd.to_numeric(X["Parch"], errors="coerce")
            X["FamilySize"] = sib.fillna(0) + par.fillna(0) + 1
            X["IsAlone"] = (X["FamilySize"] == 1).astype(int)

        if self.config.add_title and "Name" in X.columns:
            titles = X["Name"].astype("string").str.extract(TITLE_RE, expand=False).fillna("Unknown")
            titles = titles.str.strip().replace(
                {
                    "Mlle": "Miss",
                    "Ms": "Miss",
                    "Mme": "Mrs",
                    "Lady": "Royalty",
                    "Countess": "Royalty",
                    "Dona": "Royalty",
                    "Sir": "Royalty",
                    "Jonkheer": "Royalty",
                    "Don": "Royalty",
                    "Capt": "Officer",
                    "Col": "Officer",
                    "Major": "Officer",
                    "Dr": "Dr",
                    "Rev": "Clergy",
                }
            )
            X["Title"] = titles

        if self.config.add_cabin_known and "Cabin" in X.columns:
            cabin = X["Cabin"].astype("string")
            X["CabinKnown"] = (~cabin.isna()) & (cabin.str.len() > 0) & (cabin != "<NA>")
            X["CabinKnown"] = X["CabinKnown"].astype(int)

        if self.config.add_ticket_group_size and "Ticket" in X.columns and self._ticket_counts_ is not None:
            t = X["Ticket"].astype("string")
            X["TicketGroupSize"] = t.map(lambda v: self._ticket_counts_.get(str(v), 1)).astype(int)

        # Optional sanity: replace inf with nan for downstream imputers
        for c in X.select_dtypes(include=["number"]).columns:
            arr = pd.to_numeric(X[c], errors="coerce").to_numpy()
            if np.isinf(arr).any():
                X[c] = np.where(np.isinf(arr), np.nan, arr)

        return X
