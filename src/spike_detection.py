"""Price-spike component: P(price rises by >= threshold next month), plus anomaly / event helpers.

Target at month t:  price[t+1] / price[t] - 1 >= threshold.
Features at month t only use information observed at or before t.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

from .config import RANDOM_SEED
from .evaluation import chronological_split, classification_metrics, prior_shift
from .feature_engineering import expanding_same_month_mean, season_features
from .forecasting import HAS_XGBOOST, XGBRegressor  # noqa: F401  (re-exported availability check)
from .preprocessing import build_monthly, fill_gaps

try:
    from xgboost import XGBClassifier
except Exception:  # noqa: BLE001
    XGBClassifier = None

FEATURE_LABELS = {
    "chg_1": "Latest monthly price change", "chg_2": "Price change 2 months ago", "chg_3": "Price change 3 months ago",
    "chg_3m": "Price change over 3 months", "vol_6m": "Recent price volatility (6 months)",
    "price_vs_12m": "Price vs. its 12-month average", "z_chg": "Latest change vs. its usual size",
    "month_sin": "Season (sine)", "month_cos": "Season (cosine)",
    "rain_ratio": "Rainfall vs. normal for this month", "temp_anom": "Temperature anomaly (°C)",
    "dis_now": "Disaster this month", "dis_3m": "Disasters in last 3 months", "sev_now": "Disaster severity this month",
    "avail_chg": "Change in seed availability", "demand_chg": "Change in market demand", "prod_chg": "Change in seed production",
}


@dataclass
class SpikeResult:
    status: str                         # ok | insufficient | error
    message: str = ""
    threshold: float = 0.15
    model_name: str = ""
    metrics: dict = field(default_factory=dict)
    test_pred: pd.DataFrame = field(default_factory=pd.DataFrame)
    importances: pd.DataFrame = field(default_factory=pd.DataFrame)
    current: pd.DataFrame = field(default_factory=pd.DataFrame)     # one row per series
    train_features: pd.DataFrame = field(default_factory=pd.DataFrame)
    feature_names: list = field(default_factory=list)
    base_rate: float = np.nan
    split: dict = field(default_factory=dict)
    n_rows: int = 0
    n_positive: int = 0
    used_extras: list = field(default_factory=list)


def _series_frame(filled: pd.DataFrame, threshold: float) -> pd.DataFrame:
    price = filled["price"]
    chg = price.pct_change(fill_method=None)
    f = pd.DataFrame(index=filled.index)
    f["chg_1"], f["chg_2"], f["chg_3"] = chg, chg.shift(1), chg.shift(2)
    f["chg_3m"] = price / price.shift(3) - 1
    f["vol_6m"] = chg.rolling(6, min_periods=4).std()
    f["price_vs_12m"] = price / price.rolling(12, min_periods=6).mean() - 1
    past = chg.shift(1)
    f["z_chg"] = (chg - past.rolling(12, min_periods=6).mean()) / past.rolling(12, min_periods=6).std().replace(0, np.nan)
    f = f.join(season_features(f.index))
    if "rainfall" in filled and filled["rainfall"].notna().any():
        f["rain_ratio"] = (filled["rainfall"] + 1) / (expanding_same_month_mean(filled["rainfall"]) + 1)
    if "temperature" in filled and filled["temperature"].notna().any():
        f["temp_anom"] = filled["temperature"] - expanding_same_month_mean(filled["temperature"])
    if "disaster_occurred" in filled and filled["disaster_occurred"].notna().any():
        flag = filled["disaster_occurred"]
        f["dis_now"] = flag
        f["dis_3m"] = flag.rolling(3, min_periods=3).sum()
        if "disaster_severity" in filled and filled["disaster_severity"].notna().any():
            f["sev_now"] = filled["disaster_severity"].where(flag.notna()).fillna(0)
    for src, name in (("seed_availability", "avail_chg"), ("market_demand", "demand_chg"), ("seed_production", "prod_chg")):
        if src in filled and filled[src].notna().any():
            f[name] = filled[src].pct_change(fill_method=None)
    nxt = price.shift(-1) / price - 1
    imputed = filled["price_imputed"] if "price_imputed" in filled else pd.Series(False, index=filled.index)
    bad = imputed | imputed.shift(-1, fill_value=False)
    f["_next_change"] = nxt
    f["_y"] = (nxt >= threshold).astype(float).where(nxt.notna() & ~bad)
    f["_price"] = price
    return f


def build_panel(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    frames = []
    for (state, seed), _ in df.groupby(["state", "seed_type"]):
        m, _n = build_monthly(df, state, seed)
        filled = fill_gaps(m)
        if filled["price"].notna().sum() < 18:
            continue
        f = _series_frame(filled, threshold)
        f["state"], f["seed_type"] = state, seed
        frames.append(f)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames)
    out.index.name = "date"
    return out.reset_index()


def _make_model(name: str, scale_pos: float):
    if name == "XGBoost" and XGBClassifier is not None:
        return XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
                             min_child_weight=2, scale_pos_weight=scale_pos, random_state=RANDOM_SEED, n_jobs=1, verbosity=0)
    return RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=5, class_weight="balanced_subsample",
                                  random_state=RANDOM_SEED, n_jobs=1)


def train_spike_model(df: pd.DataFrame, threshold: float = 0.15, model_name: str = "Random Forest",
                      alert_threshold: float = 0.30) -> SpikeResult:
    if model_name == "XGBoost" and XGBClassifier is None:
        model_name = "Random Forest"
    res = SpikeResult("ok", threshold=threshold, model_name=model_name)
    panel = build_panel(df, threshold)
    if panel.empty:
        res.status, res.message = "insufficient", "No series has the 18+ months of prices needed to build features."
        return res
    feat = [c for c in panel.columns if not c.startswith("_") and c not in ("date", "state", "seed_type")]
    feat = [c for c in feat if panel[c].notna().mean() >= 0.8]
    res.feature_names = feat
    res.used_extras = [c for c in feat if c in ("rain_ratio", "temp_anom", "dis_now", "dis_3m", "sev_now", "avail_chg", "demand_chg", "prod_chg")]
    ok = panel[feat].notna().all(axis=1)
    lab = panel[ok & panel["_y"].notna()].sort_values("date").reset_index(drop=True)
    cur = panel[ok & panel["_y"].isna()]
    res.n_rows, res.n_positive = len(lab), int(lab["_y"].sum()) if len(lab) else 0
    if len(lab) < 150 or res.n_positive < 15:
        res.status = "insufficient"
        res.message = (f"Only {len(lab)} usable months and {res.n_positive} price spikes (>= {threshold:.0%}) found; at least 150 and 15 "
                       "are needed to train a classifier. A rule-based warning is shown instead.")
        return res
    tr, te, cutoff = chronological_split(lab["date"], 0.25, label_horizon=1)
    ytr, yte = lab.loc[tr, "_y"].astype(int), lab.loc[te, "_y"].astype(int)
    if ytr.sum() < 10 or yte.sum() < 5:
        res.status = "insufficient"
        res.message = (f"After a chronological split there are {int(ytr.sum())} spikes in training and {int(yte.sum())} in testing; "
                       "at least 10 and 5 are needed. Try a lower threshold.")
        return res
    scale = float((len(ytr) - ytr.sum()) / max(ytr.sum(), 1))
    model = _make_model(model_name, scale).fit(lab.loc[tr, feat], ytr)
    base_tr = float(ytr.mean())
    p_te = prior_shift(model.predict_proba(lab.loc[te, feat])[:, 1], base_tr)
    res.metrics = classification_metrics(yte, p_te, alert_threshold)
    res.test_pred = lab.loc[te, ["date", "state", "seed_type"]].assign(actual=yte.to_numpy(), probability=p_te)
    pi = permutation_importance(model, lab.loc[te, feat], yte, scoring="average_precision", n_repeats=5,
                                random_state=RANDOM_SEED, n_jobs=1)
    res.importances = pd.DataFrame({"feature": feat, "importance": pi.importances_mean}).sort_values("importance", ascending=False).reset_index(drop=True)
    res.split = dict(train_start=lab.loc[tr, "date"].min(), train_end=lab.loc[tr, "date"].max(),
                     test_start=lab.loc[te, "date"].min(), test_end=lab.loc[te, "date"].max(),
                     n_train=int(tr.sum()), n_test=int(te.sum()))
    final = _make_model(model_name, float((len(lab) - lab["_y"].sum()) / max(lab["_y"].sum(), 1))).fit(lab[feat], lab["_y"].astype(int))
    res.base_rate = float(lab["_y"].mean())
    res.train_features = lab[feat]
    if len(cur):
        latest = cur.sort_values("date").groupby(["state", "seed_type"]).tail(1).copy()
        latest["probability"] = prior_shift(final.predict_proba(latest[feat])[:, 1], res.base_rate)
        cur_df = latest[["state", "seed_type", "date", "probability", "_price"] + feat].rename(columns={"_price": "last_price"})
        cur_df["last_change"] = cur_df["chg_1"] if "chg_1" in cur_df else np.nan
        res.current = cur_df.reset_index(drop=True)
    return res


# -------------------------------------------------------------------- events, anomalies, rules
def historical_spikes(filled: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Observed months whose price rose by >= threshold: 'confirmed historical events'."""
    chg = filled["price"].pct_change(fill_method=None)
    ev = filled.loc[(chg >= threshold) & ~filled["price_imputed"], ["price"]].assign(change=chg)
    if "disaster_occurred" in filled:
        prev_flag = filled["disaster_occurred"].shift(1)
        ev["disaster_prev_month"] = ev.index.map(lambda d: bool(prev_flag.get(d, 0) == 1))
    return ev


def statistical_anomalies(filled: pd.DataFrame, z_threshold: float = 2.5) -> pd.DataFrame:
    """Months whose price change is unusual relative to the PREVIOUS 12 months of changes."""
    chg = filled["price"].pct_change(fill_method=None)
    past = chg.shift(1)
    mu, sd = past.rolling(12, min_periods=8).mean(), past.rolling(12, min_periods=8).std()
    z = (chg - mu) / sd.replace(0, np.nan)
    out = pd.DataFrame({"change": chg, "z_score": z})
    return out[out["z_score"].abs() >= z_threshold].dropna()


def rule_based_warning(filled: pd.DataFrame, threshold: float) -> dict:
    """Preliminary, non-probabilistic warning for series that cannot support a trained classifier."""
    chg = filled["price"].pct_change(fill_method=None)
    last = chg.iloc[-1] if len(chg) else np.nan
    z = np.nan
    an = statistical_anomalies(filled)
    if len(chg) > 12 and filled.index[-1] in an.index:
        z = an.loc[filled.index[-1], "z_score"]
    if np.isfinite(last) and last >= threshold * 0.67:
        level, msg = "watch", f"The latest monthly change ({last:+.1%}) is already close to or above the spike threshold ({threshold:.0%})."
    elif np.isfinite(z):
        level, msg = "watch", f"The latest monthly change is statistically unusual (z = {z:+.1f}) compared with the previous year."
    else:
        level, msg = "none", "No rule-based warning: recent price movements are within their usual range."
    return {"level": level, "message": msg + " This is a simple rule, not a probability."}


def explain_series(res: SpikeResult, state: str, seed: str, top: int = 8) -> pd.DataFrame:
    """Current feature values vs. their typical values, ranked by global permutation importance."""
    if res.status != "ok" or res.current.empty:
        return pd.DataFrame()
    row = res.current[(res.current["state"] == state) & (res.current["seed_type"] == seed)]
    if row.empty:
        return pd.DataFrame()
    row = row.iloc[0]
    rows = []
    for _, r in res.importances.head(top).iterrows():
        f = r["feature"]
        ref = res.train_features[f]
        val = float(row[f])
        q25, q75 = float(ref.quantile(0.25)), float(ref.quantile(0.75))
        reading = "higher than usual" if val > q75 else "lower than usual" if val < q25 else "typical"
        rows.append(dict(feature=FEATURE_LABELS.get(f, f), current=val, typical_median=float(ref.median()),
                         typical_range=f"{q25:.3g} to {q75:.3g}", importance=float(r["importance"]), reading=reading))
    return pd.DataFrame(rows)
