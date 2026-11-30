"""Monthly aggregation, gap handling, and the rolling 36-month training window."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import EXTRA_NUMERIC, MAX_GAP_FILL, MIN_TRAIN_MONTHS, WINDOW_MONTHS


class InsufficientDataError(Exception):
    """Raised when there is not enough history for a requested operation."""


@dataclass
class SeriesInfo:
    n_months_span: int          # months between first and last observation
    n_observed: int             # months with a real price
    n_missing_raw: int          # months inside the span with no observation
    n_imputed: int              # short gaps interpolated
    n_unfilled: int             # gaps too long to fill (history is cut after the last of them)
    n_duplicate_months: int     # months that had more than one record (averaged)
    n_eligible: int             # length of the contiguous history usable for training
    eligible_start: pd.Timestamp | None
    eligible_end: pd.Timestamp | None


def build_monthly(df: pd.DataFrame, state: str, seed: str) -> tuple[pd.DataFrame, int]:
    """Aggregate to one row per calendar month and reindex to a complete monthly grid.

    Duplicate monthly records are averaged (disaster flags: maximum). Months with no
    observation stay NaN here; ``fill_gaps`` decides what may be interpolated.
    """
    sub = df[(df["state"] == state) & (df["seed_type"] == seed)]
    if sub.empty:
        raise InsufficientDataError(f"No records for {state} / {seed}.")
    agg = {"price": "mean"}
    for c in EXTRA_NUMERIC:
        if c in sub and sub[c].notna().any():
            agg[c] = "mean"
    for c in ("disaster_occurred", "disaster_severity"):
        if c in sub and sub[c].notna().any():
            agg[c] = "max"
    g = sub.groupby("date").agg(agg).sort_index()
    n_dup = int((sub.groupby("date").size() > 1).sum())
    full = pd.date_range(g.index.min(), g.index.max(), freq="MS")
    m = g.reindex(full)
    m.index.name = "date"
    m["price_observed"] = m["price"].notna()
    return m, n_dup


def _fill_short_runs(s: pd.Series, max_gap: int) -> pd.Series:
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    fillable = isna & (run_len <= max_gap)
    interp = s.interpolate(method="linear", limit_area="inside")
    return s.where(~fillable, interp)


def fill_gaps(m: pd.DataFrame, max_gap: int = MAX_GAP_FILL) -> pd.DataFrame:
    """Linearly interpolate gaps of at most ``max_gap`` months *between* observations.

    Interpolated prices are flagged in ``price_imputed`` and are never used as scoring targets.
    Longer gaps remain NaN (nothing is invented).
    """
    out = m.copy()
    for c in ["price"] + [c for c in EXTRA_NUMERIC if c in out]:
        out[c] = _fill_short_runs(out[c], max_gap)
    out["price_imputed"] = (~out["price_observed"]) & out["price"].notna()
    return out


def eligible_history(m: pd.DataFrame) -> pd.DataFrame:
    """Contiguous trailing block of months with a (real or short-gap-interpolated) price."""
    na = m["price"].isna()
    if na.any():
        last_na = np.where(na.to_numpy())[0].max()
        return m.iloc[last_na + 1:]
    return m


def prepare_series(df: pd.DataFrame, state: str, seed: str) -> tuple[pd.DataFrame, pd.DataFrame, SeriesInfo]:
    """Return (full_monthly_filled, eligible_history, info) for one state/seed series."""
    m, n_dup = build_monthly(df, state, seed)
    filled = fill_gaps(m)
    hist = eligible_history(filled)
    info = SeriesInfo(
        n_months_span=len(m), n_observed=int(m["price_observed"].sum()),
        n_missing_raw=int((~m["price_observed"]).sum()),
        n_imputed=int(filled["price_imputed"].sum()),
        n_unfilled=int(filled["price"].isna().sum()),
        n_duplicate_months=n_dup, n_eligible=len(hist),
        eligible_start=hist.index.min() if len(hist) else None,
        eligible_end=hist.index.max() if len(hist) else None,
    )
    return filled, hist, info


def training_window(hist: pd.DataFrame, origin: pd.Timestamp | None = None, window: int = WINDOW_MONTHS) -> pd.DataFrame:
    """Latest ``window`` eligible months ending at ``origin`` (default: last month).

    Nothing after the forecast origin can enter the window, and the window never exceeds ``window`` rows.
    """
    h = hist if origin is None else hist.loc[:origin]
    win = h.tail(window)
    assert len(win) <= window, "training window exceeds the configured limit"
    if origin is not None and len(win):
        assert win.index.max() <= origin, "training window leaks past the forecast origin"
    return win


def require_min_history(win: pd.DataFrame, minimum: int = MIN_TRAIN_MONTHS) -> None:
    if len(win) < minimum:
        raise InsufficientDataError(
            f"Only {len(win)} usable consecutive monthly observations are available; at least {minimum} are required."
        )


def describe_window(win: pd.DataFrame) -> dict:
    return {
        "start": win.index.min(), "end": win.index.max(), "n_months": len(win),
        "n_imputed": int(win["price_imputed"].sum()) if "price_imputed" in win else 0,
    }
