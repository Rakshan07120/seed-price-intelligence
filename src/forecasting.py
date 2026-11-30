"""Forecasting models and the rolling-window forecast entry point.

All models share one interface: they receive ONLY the training window (<= 36 months,
ending at the forecast origin) and return forecasts for the following months.
Future actual prices are never visible to a model. Multi-step forecasts are recursive
(XGBoost) or model-based (SARIMAX, regression, seasonal naive).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

from .config import MIN_TRAIN_MONTHS, RANDOM_SEED, WINDOW_MONTHS
from .feature_engineering import climatology_future, season_features, usable_exog
from .preprocessing import InsufficientDataError, require_min_history, training_window

try:  # optional dependency
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except Exception:  # noqa: BLE001
    XGBRegressor = None
    HAS_XGBOOST = False

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    HAS_STATSMODELS = True
except Exception:  # noqa: BLE001
    SARIMAX = None
    HAS_STATSMODELS = False

MODEL_NAMES = ["Seasonal Naive", "Linear Regression", "SARIMAX", "XGBoost"]
Z95 = 1.959964


class ModelUnavailableError(Exception):
    """The model cannot run (missing library or fit failure)."""


@dataclass
class ForecastResult:
    model: str
    dates: pd.DatetimeIndex
    mean: np.ndarray
    lower: np.ndarray | None
    upper: np.ndarray | None
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    n_train: int
    notes: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        out = pd.DataFrame({"date": self.dates, "forecast": np.round(self.mean, 2)})
        out["lower_95"] = np.round(self.lower, 2) if self.lower is not None else np.nan
        out["upper_95"] = np.round(self.upper, 2) if self.upper is not None else np.nan
        return out


def available_models() -> dict[str, str | None]:
    """model -> None if usable, else the reason it is unavailable."""
    return {
        "Seasonal Naive": None,
        "Linear Regression": None,
        "SARIMAX": None if HAS_STATSMODELS else "statsmodels is not installed",
        "XGBoost": None if HAS_XGBOOST else "xgboost is not installed (optional)",
    }


def _future_index(train: pd.DataFrame, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(train.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")


def _clip_pos(a):
    return None if a is None else np.clip(a, 0, None)


# --------------------------------------------------------------------------- seasonal naive
def _seasonal_naive(train, horizon, use_exog):
    y = train["price"].to_numpy(float)
    n = len(y)
    if n < 13:
        raise InsufficientDataError("Seasonal naive needs at least 13 months of history.")
    mean = np.array([y[n - 12 + ((h - 1) % 12)] for h in range(1, horizon + 1)])
    d = y[12:] - y[:-12]
    sd = d.std(ddof=1) if len(d) >= 3 else np.nan
    k = np.array([math.ceil(h / 12) for h in range(1, horizon + 1)])
    half = Z95 * sd * np.sqrt(k) if np.isfinite(sd) else None
    lo = _clip_pos(mean - half) if half is not None else None
    hi = mean + half if half is not None else None
    return mean, lo, hi, ["Repeats the price from the same month one year earlier. Interval uses the spread of year-over-year differences."], {}


# --------------------------------------------------------------------------- linear regression
def _lr_design(index: pd.DatetimeIndex, t0: pd.Timestamp, harmonics: int) -> pd.DataFrame:
    t = ((index.year - t0.year) * 12 + (index.month - t0.month)).astype(float)
    cols = {"t": np.asarray(t)}
    m = np.asarray(index.month)
    for k in range(1, harmonics + 1):
        cols[f"sin{k}"] = np.sin(2 * np.pi * k * m / 12)
        cols[f"cos{k}"] = np.cos(2 * np.pi * k * m / 12)
    return pd.DataFrame(cols, index=index)


def _linear_regression(train, horizon, use_exog):
    n = len(train)
    harmonics = 2 if n >= 30 else 1
    t0 = train.index[0]
    X = _lr_design(train.index, t0, harmonics)
    y = train["price"].to_numpy(float)
    model = LinearRegression().fit(X, y)
    fidx = _future_index(train, horizon)
    Xf = _lr_design(fidx, t0, harmonics)
    mean = model.predict(Xf)
    # Classical OLS prediction interval
    A = np.column_stack([np.ones(n), X.to_numpy()])
    Af = np.column_stack([np.ones(horizon), Xf.to_numpy()])
    dof = max(n - A.shape[1], 1)
    resid = y - model.predict(X)
    s2 = float(resid @ resid) / dof
    XtX_inv = np.linalg.pinv(A.T @ A)
    var = s2 * (1 + np.einsum("ij,jk,ik->i", Af, XtX_inv, Af))
    tcrit = stats.t.ppf(0.975, dof)
    half = tcrit * np.sqrt(var)
    notes = ["Linear time trend plus seasonal sine/cosine terms. Interval assumes independent residuals, so it may be too narrow."]
    return mean, _clip_pos(mean - half), mean + half, notes, {"harmonics": harmonics}


# --------------------------------------------------------------------------- SARIMAX
def _sarimax(train, horizon, use_exog):
    if not HAS_STATSMODELS:
        raise ModelUnavailableError("statsmodels is not installed.")
    n = len(train)
    y = train["price"].to_numpy(float)
    notes = []
    cols = usable_exog(train) if use_exog else []
    if use_exog and not cols:
        notes.append("Weather regressors were requested but are missing or constant in the training window; model fitted without them.")
    fidx = _future_index(train, horizon)
    ex_tr = ex_fut = None
    if cols:
        mu, sd = train[cols].mean(), train[cols].std()
        ex_tr = ((train[cols] - mu) / sd).to_numpy()
        ex_fut = ((climatology_future(train, cols, fidx) - mu) / sd).to_numpy()
        notes.append(f"Weather regressors ({', '.join(cols)}): future values are unknown, so each future month uses its "
                     "average within the training window. This is an assumption, not a weather forecast.")
    seasonal_opts = [(0, 0, 0, 0)] + ([(1, 0, 0, 12)] if n >= 30 else [])
    if n < 30:
        notes.append("Fewer than 30 months: seasonal ARMA terms were not tried to avoid over-fitting.")
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order in [(1, 1, 0), (0, 1, 1), (1, 1, 1)]:
            for sorder in seasonal_opts:
                for trend in ("n", "c"):
                    try:
                        res = SARIMAX(y, exog=ex_tr, order=order, seasonal_order=sorder, trend=trend,
                                      enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=100)
                    except Exception:  # noqa: BLE001
                        continue
                    if not np.isfinite(res.aic):
                        continue
                    if best is None or res.aic < best[0]:
                        best = (res.aic, res, order, sorder, trend)
        if best is None:
            raise ModelUnavailableError("SARIMAX could not be fitted to this series.")
        _, res, order, sorder, trend = best
        fc = res.get_forecast(steps=horizon, exog=ex_fut)
        mean = np.asarray(fc.predicted_mean)
        ci = np.asarray(fc.conf_int(alpha=0.05))
    if not np.all(np.isfinite(mean)):
        raise ModelUnavailableError("SARIMAX produced non-finite forecasts.")
    notes.append(f"Selected by AIC: order={order}, seasonal={sorder}, trend='{trend}'.")
    return mean, _clip_pos(ci[:, 0]), ci[:, 1], notes, {"order": order, "seasonal_order": sorder, "trend": trend, "exog": cols}


# --------------------------------------------------------------------------- XGBoost
def _xgb_vector(v: list[float], month: int, use12: bool, exog_vec: list[float]) -> list[float]:
    r1, r2, r3 = v[-1] / v[-2] - 1, v[-2] / v[-3] - 1, v[-3] / v[-4] - 1
    ratio = v[-1] / float(np.mean(v[-12:])) - 1
    row = [r1, r2, r3, ratio, math.sin(2 * math.pi * month / 12), math.cos(2 * math.pi * month / 12)]
    if use12:
        row.append(v[-12] / v[-13] - 1)
    return row + list(exog_vec)


def _xgboost(train, horizon, use_exog):
    if not HAS_XGBOOST:
        raise ModelUnavailableError("xgboost is not installed.")
    n = len(train)
    y = train["price"].to_numpy(float)
    use12 = n >= 30
    t_min = 13 if use12 else 4
    cols = usable_exog(train) if use_exog else []
    ex_hist = train[cols].to_numpy(float) if cols else np.zeros((n, 0))
    X, tgt = [], []
    for t in range(t_min, n):
        X.append(_xgb_vector(list(y[:t]), train.index[t].month, use12, list(ex_hist[t - 1])))
        tgt.append(y[t] / y[t - 1] - 1)
    if len(X) < 12:
        raise InsufficientDataError("Too few training rows for XGBoost after creating lag features.")
    model = XGBRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.9, min_child_weight=2,
                         random_state=RANDOM_SEED, n_jobs=1, verbosity=0)
    model.fit(np.array(X), np.array(tgt))
    fidx = _future_index(train, horizon)
    clim = climatology_future(train, cols, fidx) if cols else None
    hist = list(y)
    preds = []
    for k, d in enumerate(fidx):
        if cols:
            exv = list(ex_hist[-1]) if k == 0 else list(clim.iloc[k - 1])
        else:
            exv = []
        r = float(model.predict(np.array([_xgb_vector(hist, d.month, use12, exv)]))[0])
        nxt = hist[-1] * (1 + r)
        hist.append(nxt)
        preds.append(nxt)
    notes = ["Gradient-boosted trees on lagged price changes, mean-reversion and seasonal features; multi-step forecasts are recursive. "
             "XGBoost provides no statistical interval, so none is shown."]
    if cols:
        notes.append(f"Weather features ({', '.join(cols)}) use the last known value for step 1 and training-window monthly averages afterwards.")
    return np.array(preds), None, None, notes, {"exog": cols, "n_rows": len(X)}


_MODEL_FUNCS = {
    "Seasonal Naive": _seasonal_naive,
    "Linear Regression": _linear_regression,
    "SARIMAX": _sarimax,
    "XGBoost": _xgboost,
}


def forecast_from_window(model: str, train: pd.DataFrame, horizon: int, use_exog: bool = False) -> ForecastResult:
    """Fit ``model`` on ``train`` (the already-cut window) and forecast ``horizon`` months."""
    if model not in _MODEL_FUNCS:
        raise ValueError(f"Unknown model '{model}'.")
    if train["price"].isna().any():
        raise InsufficientDataError("Training window contains missing prices.")
    if len(train) > WINDOW_MONTHS:
        raise AssertionError("Training window longer than the configured rolling window.")
    require_min_history(train, MIN_TRAIN_MONTHS)
    mean, lo, hi, notes, meta = _MODEL_FUNCS[model](train, horizon, use_exog)
    if horizon > 1:
        notes = notes + ["Longer horizons are more uncertain: errors compound with each step ahead."]
    return ForecastResult(model=model, dates=_future_index(train, horizon), mean=np.asarray(mean, float),
                          lower=lo, upper=hi, train_start=train.index[0], train_end=train.index[-1],
                          n_train=len(train), notes=notes, meta=meta)


def run_forecast(hist: pd.DataFrame, model: str, horizon: int, window: int = WINDOW_MONTHS,
                 use_exog: bool = False, origin: pd.Timestamp | None = None) -> ForecastResult:
    """Rolling-window forecast: cut the latest ``window`` eligible months up to ``origin`` and forecast."""
    win = training_window(hist, origin=origin, window=window)
    return forecast_from_window(model, win, horizon, use_exog)
