"""Feature builders. Every feature at month t uses information available at or before t."""
from __future__ import annotations

import numpy as np
import pandas as pd


def season_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    m = np.asarray(index.month)
    return pd.DataFrame({"month_sin": np.sin(2 * np.pi * m / 12), "month_cos": np.cos(2 * np.pi * m / 12)}, index=index)


def usable_exog(train: pd.DataFrame, candidates=("rainfall", "temperature")) -> list[str]:
    """Weather columns with no gaps and some variation inside the training window."""
    cols = []
    for c in candidates:
        if c in train and train[c].notna().all() and train[c].nunique() > 3 and train[c].std() > 1e-9:
            cols.append(c)
    return cols


def climatology_future(train: pd.DataFrame, cols: list[str], future_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Future weather is unknown, so assume the training-window average for that calendar month."""
    out = {}
    for c in cols:
        by_month = train[c].groupby(train.index.month).mean()
        overall = train[c].mean()
        out[c] = [by_month.get(m, overall) for m in future_index.month]
    return pd.DataFrame(out, index=future_index)


def expanding_same_month_mean(s: pd.Series) -> pd.Series:
    """Mean of the *previous* observations for the same calendar month (no look-ahead)."""
    return s.groupby(s.index.month).transform(lambda x: x.shift(1).expanding().mean())
