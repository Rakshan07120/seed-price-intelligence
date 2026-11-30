"""Chronological evaluation utilities (no random splitting anywhere)."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from .config import MIN_TRAIN_MONTHS, WINDOW_MONTHS
from .forecasting import available_models, run_forecast


def mae(a, p) -> float:
    a, p = np.asarray(a, float), np.asarray(p, float)
    return float(np.mean(np.abs(a - p)))


def rmse(a, p) -> float:
    a, p = np.asarray(a, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((a - p) ** 2)))


def mape(a, p) -> float:
    a, p = np.asarray(a, float), np.asarray(p, float)
    return float(np.mean(np.abs((a - p) / a)) * 100)


@dataclass
class ValidationResult:
    horizon: int
    window: int
    predictions: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    origins: list = field(default_factory=list)
    failures: dict = field(default_factory=dict)
    message: str | None = None          # set when validation could not be performed
    best_model: str | None = None

    @property
    def available(self) -> bool:
        return not self.predictions.empty


def rolling_origin_validation(hist: pd.DataFrame, models: list[str], horizon: int = 1, n_origins: int = 6,
                              window: int = WINDOW_MONTHS, use_exog: bool = False) -> ValidationResult:
    """Rolling-origin evaluation.

    For each origin o (the last month of that fold's training window):
      * train on the latest <= ``window`` months ending at o,
      * forecast months o+1 ... o+horizon,
      * score against the actual prices of those months (interpolated months are never scored).
    Origins step backwards from the latest one that still has ``horizon`` actual months afterwards.
    """
    res = ValidationResult(horizon=horizon, window=window)
    n = len(hist)
    last_origin_pos = n - 1 - horizon
    first_possible = MIN_TRAIN_MONTHS - 1
    if last_origin_pos < first_possible:
        res.message = (f"Not enough history to validate a {horizon}-month-ahead forecast: need at least "
                       f"{MIN_TRAIN_MONTHS + horizon} consecutive months, have {n}.")
        return res
    positions = [p for p in range(last_origin_pos, first_possible - 1, -1)][:n_origins][::-1]
    rows = []
    fails: dict = {m: 0 for m in models}
    avail = available_models()
    for pos in positions:
        origin = hist.index[pos]
        actual = hist.iloc[pos + 1: pos + 1 + horizon]
        for m in models:
            if avail.get(m):
                fails[m] += 1
                continue
            try:
                fc = run_forecast(hist, m, horizon, window=window, use_exog=use_exog, origin=origin)
            except Exception:  # noqa: BLE001 - a failed fold is recorded in `failures`, not hidden
                fails[m] += 1
                continue
            assert fc.train_end == origin and fc.n_train <= window            # leakage guards
            assert fc.dates[0] > fc.train_end
            for k, (d, p) in enumerate(zip(fc.dates, fc.mean), start=1):
                if d not in actual.index:
                    continue
                if "price_imputed" in actual.columns and bool(actual.loc[d, "price_imputed"]):
                    continue   # never score against interpolated values
                rows.append(dict(model=m, origin=origin, target_date=d, step=k, actual=float(actual.loc[d, "price"]),
                                 predicted=float(p), train_start=fc.train_start, train_end=fc.train_end, n_train=fc.n_train))
    res.failures = fails
    res.origins = [hist.index[p] for p in positions]
    if not rows:
        res.message = "No forecasts could be scored (all model fits failed or targets were interpolated)."
        return res
    pred = pd.DataFrame(rows)
    res.predictions = pred
    summ = []
    for m, g in pred.groupby("model"):
        summ.append(dict(Model=m, MAE=mae(g.actual, g.predicted), RMSE=rmse(g.actual, g.predicted),
                         MAPE_pct=mape(g.actual, g.predicted), Forecasts=len(g), Origins=g.origin.nunique(),
                         Failed_folds=fails.get(m, 0)))
    res.summary = pd.DataFrame(summ).sort_values("RMSE").reset_index(drop=True)
    res.best_model = str(res.summary.iloc[0]["Model"])
    return res


# ---------------------------------------------------------------- classification helpers
def chronological_split(dates: pd.Series, test_fraction: float = 0.25, label_horizon: int = 1):
    """Boolean masks (train, test). Test = latest ``test_fraction`` of distinct months.

    Training rows whose label window (t+1..t+label_horizon) overlaps the test period are purged,
    so no information about test-period outcomes reaches training.
    """
    uniq = np.sort(pd.Series(dates).dropna().unique())
    cutoff = uniq[int(len(uniq) * (1 - test_fraction))]
    cutoff = pd.Timestamp(cutoff)
    train_end = cutoff - pd.DateOffset(months=label_horizon)
    d = pd.to_datetime(dates)
    return (d < train_end).to_numpy(), (d >= cutoff).to_numpy(), cutoff


def prior_shift(p: np.ndarray, base_rate: float) -> np.ndarray:
    """Undo class-balanced weighting so probabilities reflect the real event rate."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    odds = p / (1 - p) * (base_rate / (1 - base_rate))
    return odds / (1 + odds)


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, float)
    pred = (p >= threshold).astype(int)
    out = dict(n=int(len(y)), positives=int(y.sum()), prevalence=float(y.mean()) if len(y) else np.nan, threshold=threshold)
    out["precision"] = float(precision_score(y, pred, zero_division=0))
    out["recall"] = float(recall_score(y, pred, zero_division=0))
    out["f1"] = float(f1_score(y, pred, zero_division=0))
    if 0 < y.sum() < len(y):
        out["pr_auc"] = float(average_precision_score(y, p))
        out["roc_auc"] = float(roc_auc_score(y, p))
    else:
        out["pr_auc"] = out["roc_auc"] = np.nan
    out["brier"] = float(brier_score_loss(y, p))
    out["confusion"] = confusion_matrix(y, pred, labels=[0, 1]).tolist()
    out["skill_ratio"] = (out["pr_auc"] / out["prevalence"]) if out["prevalence"] and np.isfinite(out["pr_auc"]) else np.nan
    return out


def risk_category(p: float, alert_threshold: float) -> str:
    """Low / Moderate / High, anchored to the user's alert threshold."""
    if p >= alert_threshold:
        return "High"
    if p >= alert_threshold / 2:
        return "Moderate"
    return "Low"
