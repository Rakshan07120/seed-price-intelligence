"""Disaster-risk component: P(at least one disaster in the next `horizon` months), per state.

This is a statistical risk estimate learned from historical weather and disaster records.
It is NOT a forecast of specific disasters and cannot be expected to catch every event.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

from .config import RANDOM_SEED
from .data_generator import NO_DISASTER
from .evaluation import chronological_split, classification_metrics, prior_shift
from .feature_engineering import expanding_same_month_mean, season_features

FEATURE_LABELS = {
    "rain_ratio": "Rainfall vs. normal for this month",
    "rain_ratio_3m": "3-month average rainfall vs. normal",
    "temp_anom": "Temperature anomaly (°C)",
    "temp_anom_3m": "3-month average temperature anomaly",
    "rainfall": "Rainfall this month (mm)",
    "dis_now": "Disaster this month",
    "dis_3m": "Disasters in last 3 months",
    "dis_12m": "Disasters in last 12 months",
    "sev_3m": "Peak severity in last 3 months",
    "month_sin": "Season (sine)", "month_cos": "Season (cosine)",
}


@dataclass
class DisasterResult:
    status: str                         # ok | insufficient | no_flag | no_weather
    message: str = ""
    horizon: int = 3
    metrics: dict = field(default_factory=dict)
    test_pred: pd.DataFrame = field(default_factory=pd.DataFrame)
    importances: pd.DataFrame = field(default_factory=pd.DataFrame)
    current: pd.DataFrame = field(default_factory=pd.DataFrame)
    base_rate: float = np.nan
    split: dict = field(default_factory=dict)
    n_rows: int = 0
    n_positive: int = 0


def state_panel(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """One complete monthly frame per state (weather and disasters are state-level)."""
    out = {}
    for state, g in df.groupby("state"):
        agg = {c: "mean" for c in ("rainfall", "temperature") if c in g}
        agg.update({c: "max" for c in ("disaster_occurred", "disaster_severity") if c in g})
        s = g.groupby("date").agg(agg).sort_index()
        typ = g[g["disaster_type"].notna() & (g["disaster_type"] != NO_DISASTER)].groupby("date")["disaster_type"].first() \
            if "disaster_type" in g else pd.Series(dtype=object)
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="MS"))
        s.index.name = "date"
        s["disaster_type"] = typ.reindex(s.index)
        out[state] = s
    return out


def _state_features(g: pd.DataFrame, horizon: int) -> pd.DataFrame:
    X = pd.DataFrame(index=g.index)
    if g["rainfall"].notna().mean() >= 0.8:
        clim = expanding_same_month_mean(g["rainfall"])
        X["rain_ratio"] = (g["rainfall"] + 1) / (clim + 1)
        X["rain_ratio_3m"] = X["rain_ratio"].rolling(3, min_periods=2).mean()
    if g["temperature"].notna().mean() >= 0.8:
        tclim = expanding_same_month_mean(g["temperature"])
        X["temp_anom"] = g["temperature"] - tclim
        X["temp_anom_3m"] = X["temp_anom"].rolling(3, min_periods=2).mean()
    flag = g["disaster_occurred"]
    X["dis_now"] = flag
    X["dis_3m"] = flag.rolling(3, min_periods=3).sum()
    X["dis_12m"] = flag.rolling(12, min_periods=12).sum()
    if g["disaster_severity"].notna().any():
        X["sev_3m"] = g["disaster_severity"].where(flag.notna()).fillna(0).rolling(3, min_periods=1).max()
    X = X.join(season_features(g.index))
    fut = pd.concat([flag.shift(-k) for k in range(1, horizon + 1)], axis=1)
    y = fut.max(axis=1).where(fut.notna().all(axis=1))          # label needs ALL future months known
    X["_y"] = y
    return X


def train_disaster_model(df: pd.DataFrame, horizon: int = 3, alert_threshold: float = 0.30) -> DisasterResult:
    horizon = int(horizon)
    if "disaster_occurred" not in df or df["disaster_occurred"].notna().mean() < 0.8:
        return DisasterResult("no_flag", "A disaster_occurred column (1/0) with at least 80% of rows filled is required.", horizon)
    w_ok = [c for c in ("rainfall", "temperature") if c in df and df[c].notna().mean() >= 0.8]
    if not w_ok:
        return DisasterResult("no_weather", "Disaster dates alone cannot support a forecast. Add rainfall and/or temperature observations.", horizon)

    panels = state_panel(df)
    frames = []
    multi = len(panels) > 1
    for state, g in panels.items():
        X = _state_features(g, horizon)
        X["state"] = state
        frames.append(X)
    full = pd.concat(frames)
    full.index.name = "date"
    full = full.reset_index()
    feat_cols = [c for c in full.columns if c not in ("date", "state", "_y")]
    if multi:
        dummies = pd.get_dummies(full["state"], prefix="state", dtype=float)
        full = pd.concat([full, dummies], axis=1)
        feat_cols += list(dummies.columns)
    feat_ok = full[feat_cols].notna().all(axis=1)
    lab = full[feat_ok & full["_y"].notna()].copy().sort_values("date").reset_index(drop=True)
    cur = full[feat_ok & full["_y"].isna()]
    res = DisasterResult("ok", horizon=horizon, n_rows=len(lab), n_positive=int(lab["_y"].sum()) if len(lab) else 0)
    if len(lab) < 100 or res.n_positive < 15:
        res.status = "insufficient"
        res.message = (f"Only {len(lab)} labelled state-months and {res.n_positive} disaster-window positives are available; "
                       "at least 100 and 15 are needed for a trained estimate.")
        return res
    tr, te, cutoff = chronological_split(lab["date"], 0.25, label_horizon=horizon)
    ytr, yte = lab.loc[tr, "_y"].astype(int), lab.loc[te, "_y"].astype(int)
    if ytr.sum() < 10 or yte.sum() < 5:
        res.status = "insufficient"
        res.message = (f"After a chronological split the training set has {int(ytr.sum())} and the test set {int(yte.sum())} "
                       "positive examples; at least 10 and 5 are needed.")
        return res

    def make():
        return RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=5, class_weight="balanced_subsample",
                                      random_state=RANDOM_SEED, n_jobs=1)
    rf = make().fit(lab.loc[tr, feat_cols], ytr)
    base_tr = float(ytr.mean())
    p_te = prior_shift(rf.predict_proba(lab.loc[te, feat_cols])[:, 1], base_tr)
    res.metrics = classification_metrics(yte, p_te, alert_threshold)
    res.metrics["baseline_always_base_rate_brier"] = float(np.mean((yte - base_tr) ** 2))
    res.test_pred = lab.loc[te, ["date", "state"]].assign(actual=yte.to_numpy(), probability=p_te)
    pi = permutation_importance(rf, lab.loc[te, feat_cols], yte, scoring="average_precision", n_repeats=5,
                                random_state=RANDOM_SEED, n_jobs=1)
    imp = pd.DataFrame({"feature": feat_cols, "importance": pi.importances_mean, "impurity_importance": rf.feature_importances_})
    res.importances = imp[~imp.feature.str.startswith("state_")].sort_values("importance", ascending=False).reset_index(drop=True)
    res.split = dict(train_start=lab.loc[tr, "date"].min(), train_end=lab.loc[tr, "date"].max(),
                     test_start=lab.loc[te, "date"].min(), test_end=lab.loc[te, "date"].max(),
                     n_train=int(tr.sum()), n_test=int(te.sum()), purge_months=horizon)

    # Final model: refit on every labelled month so the current estimate uses the latest information.
    final = make().fit(lab[feat_cols], lab["_y"].astype(int))
    res.base_rate = float(lab["_y"].mean())
    if len(cur):
        latest = cur.sort_values("date").groupby("state").tail(1)
        p_now = prior_shift(final.predict_proba(latest[feat_cols])[:, 1], res.base_rate)
        res.current = latest[["state", "date"]].assign(probability=p_now).reset_index(drop=True)
    return res
