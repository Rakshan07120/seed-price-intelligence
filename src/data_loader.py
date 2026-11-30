"""CSV loading, column auto-detection, mapping and validation.

Design rule: invalid records are never silently turned into plausible values. Rows that
cannot be used are dropped *and reported*; optional values that cannot be parsed become
missing (NaN) *and reported*.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import ALL_COLUMNS, COLUMN_HELP, EXTRA_NUMERIC, REQUIRED_COLUMNS

ALIASES = {
    "date": ["date", "month", "period", "timestamp", "monthyear", "observationdate", "time", "yearmonth"],
    "price": ["price", "seedprice", "priceperkg", "avgprice", "averageprice", "modalprice", "rate", "cost"],
    "state": ["state", "region", "province", "statename"],
    "seed_type": ["seedtype", "seed", "variety", "seedvariety", "crop", "cropvariety", "commodity"],
    "rainfall": ["rainfall", "rain", "precipitation", "rainmm", "rainfallmm"],
    "temperature": ["temperature", "temp", "avgtemp", "meantemp", "temperaturec"],
    "disaster_occurred": ["disasteroccurred", "disaster", "isdisaster", "disasterflag", "calamity"],
    "disaster_type": ["disastertype", "calamitytype", "eventtype"],
    "disaster_severity": ["disasterseverity", "severity", "calamityseverity"],
    "seed_production": ["seedproduction", "production", "output"],
    "seed_availability": ["seedavailability", "availability", "supply", "stock"],
    "market_demand": ["marketdemand", "demand"],
}
_TRUE = {"1", "1.0", "true", "t", "yes", "y"}
_FALSE = {"0", "0.0", "false", "f", "no", "n"}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def detect_columns(columns) -> dict:
    """Best-effort mapping app-field -> CSV column (None when nothing matches)."""
    norm = {c: _norm(c) for c in columns}
    used: set = set()
    mapping: dict = {}
    for field_name in ALL_COLUMNS:
        mapping[field_name] = None
        for alias in ALIASES[field_name]:
            hit = next((c for c, n in norm.items() if n == alias and c not in used), None)
            if hit is not None:
                mapping[field_name] = hit
                used.add(hit)
                break
    # Second pass: looser "contains" match for fields still unmapped (e.g. "Seed Price (Rs/kg)" -> price).
    # Price is handled first and short aliases are skipped so "seed" cannot claim a price column.
    priority = ["date", "price"] + [f for f in ALL_COLUMNS if f not in ("date", "price")]
    for field_name in priority:
        if mapping[field_name] is not None:
            continue
        for alias in sorted(ALIASES[field_name], key=len, reverse=True):
            if len(alias) < 5:
                continue
            hit = next((c for c, n in norm.items() if alias in n and c not in used), None)
            if hit is not None:
                mapping[field_name] = hit
                used.add(hit)
                break
    return mapping


@dataclass
class ValidationReport:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    info: list = field(default_factory=list)
    dropped: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def ok(self) -> bool:
        return not self.errors


def read_csv_bytes(data: bytes) -> tuple[pd.DataFrame | None, str | None]:
    """Parse uploaded bytes. Returns (df, error_message)."""
    if not data:
        return None, "The file is empty."
    last_err = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(data), encoding=enc)
            if df.shape[1] < 2:
                return None, "The file has fewer than two columns. Check that it is comma-separated."
            if df.empty:
                return None, "The file has a header but no data rows."
            return df, None
        except Exception as exc:  # noqa: BLE001 - surface any parser failure to the user
            last_err = exc
    return None, f"Could not read the file as CSV ({last_err})."


def apply_mapping(raw: pd.DataFrame, mapping: dict, dayfirst: bool = False,
                  blank_disaster_as_zero: bool = False) -> tuple[pd.DataFrame | None, ValidationReport]:
    """Map user columns onto the app schema and validate. Returns (clean_df | None, report)."""
    rep = ValidationReport()
    mapping = {k: v for k, v in mapping.items() if v}
    for req in REQUIRED_COLUMNS:
        if req not in mapping:
            rep.errors.append(f"Required field '{req}' is not mapped. Choose the CSV column that holds it.")
    seen: dict = {}
    for k, v in mapping.items():
        if v in seen:
            rep.errors.append(f"CSV column '{v}' is mapped to both '{seen[v]}' and '{k}'.")
        seen[v] = k
    missing_cols = [v for v in mapping.values() if v not in raw.columns]
    if missing_cols:
        rep.errors.append(f"Mapped columns not found in the file: {missing_cols}")
    if rep.errors:
        return None, rep

    work = pd.DataFrame({k: raw[v] for k, v in mapping.items()})
    work["_line"] = np.arange(len(work)) + 2          # CSV line number (header is line 1)
    dropped = []

    # --- date -------------------------------------------------------------------------
    parsed = pd.to_datetime(work["date"], errors="coerce", dayfirst=dayfirst, format="mixed")
    bad = parsed.isna()
    if bad.any():
        dropped.append(work[bad].assign(_reason="Missing or unreadable date"))
        rep.warnings.append(f"{int(bad.sum())} row(s) dropped: date missing or not recognised "
                            f"(e.g. line {int(work.loc[bad, '_line'].iloc[0])}). Try the day-first option if your dates are DD/MM/YYYY.")
    work["date"] = parsed

    # --- price ------------------------------------------------------------------------
    price = pd.to_numeric(work["price"], errors="coerce")
    bad_price = price.isna() | ~np.isfinite(price) | (price <= 0)
    bad_price &= ~bad
    if bad_price.any():
        dropped.append(work[bad_price].assign(_reason="Price missing, non-numeric, or not positive"))
        rep.warnings.append(f"{int(bad_price.sum())} row(s) dropped: price missing, non-numeric or <= 0 "
                            f"(e.g. line {int(work.loc[bad_price, '_line'].iloc[0])}).")
    work["price"] = price
    keep = ~(bad | bad_price)
    work = work[keep].copy()
    rep.dropped = pd.concat(dropped, ignore_index=True) if dropped else pd.DataFrame()
    if len(work) < 12:
        rep.errors.append(f"Only {len(work)} valid rows remain after validation; at least 12 are needed.")
        return None, rep

    if (work["date"].dt.day != 1).any():
        rep.info.append("Dates were normalised to the first day of their month (monthly analysis).")
    work["date"] = work["date"].dt.to_period("M").dt.to_timestamp()

    # --- state / seed ---------------------------------------------------------------
    for col in ("state", "seed_type"):
        if col not in work.columns:
            work[col] = "All"
            rep.info.append(f"No '{col}' column mapped: all rows are treated as one series labelled 'All'.")
        else:
            s = work[col].astype("object").where(work[col].notna(), None)
            s = s.map(lambda v: str(v).strip() if v is not None else None)
            blanks = s.isna() | (s == "")
            if blanks.any():
                rep.warnings.append(f"{int(blanks.sum())} row(s) have a blank '{col}'; they are labelled 'Unspecified'.")
            work[col] = s.where(~blanks, "Unspecified")

    # --- optional numeric columns ---------------------------------------------------
    ranges = {"rainfall": (0, 5000), "temperature": (-50, 60), "seed_production": (0, np.inf),
              "seed_availability": (0, np.inf), "market_demand": (0, np.inf), "disaster_severity": (0, np.inf)}
    for col in EXTRA_NUMERIC + ["disaster_severity"]:
        if col not in work.columns:
            work[col] = np.nan
            continue
        before = work[col].notna() & (work[col].astype(str).str.strip() != "")
        num = pd.to_numeric(work[col], errors="coerce")
        unparsable = int((before & num.isna()).sum())
        lo, hi = ranges[col]
        out_of_range = (num < lo) | (num > hi)
        n_oor = int(out_of_range.sum())
        num = num.mask(out_of_range)
        if unparsable or n_oor:
            rep.warnings.append(f"'{col}': {unparsable} non-numeric and {n_oor} out-of-range value(s) were set to missing (not replaced).")
        work[col] = num

    # --- disaster flag / type -------------------------------------------------------
    if "disaster_occurred" in work.columns:
        txt = work["disaster_occurred"].astype("object").map(lambda v: str(v).strip().lower() if pd.notna(v) else "")
        flag = pd.Series(np.nan, index=work.index)
        flag[txt.isin(_TRUE)] = 1.0
        flag[txt.isin(_FALSE)] = 0.0
        unknown = (txt != "") & flag.isna()
        if unknown.any():
            rep.warnings.append(f"'disaster_occurred': {int(unknown.sum())} value(s) not recognised as yes/no/1/0; set to missing.")
        if blank_disaster_as_zero:
            n_blank = int((txt == "").sum())
            flag[txt == ""] = 0.0
            if n_blank:
                rep.info.append(f"{n_blank} blank disaster flag(s) were treated as 'no disaster' (your choice).")
        work["disaster_occurred"] = flag
    else:
        work["disaster_occurred"] = np.nan
    work["disaster_type"] = work["disaster_type"].astype("object") if "disaster_type" in work.columns else np.nan

    # --- duplicates / gaps / outliers ----------------------------------------------
    key = ["state", "seed_type", "date"]
    n_dup = int(work.duplicated(key, keep="first").sum())
    if n_dup:
        rep.warnings.append(f"{n_dup} row(s) share the same state, seed type and month. They will be averaged "
                            "(disaster flags: maximum), not discarded.")
    gaps = 0
    short = []
    for (s, v), g in work.groupby(["state", "seed_type"]):
        months = g["date"].drop_duplicates()
        span = (months.max().year - months.min().year) * 12 + months.max().month - months.min().month + 1
        gaps += span - months.nunique()
        if months.nunique() < 24:
            short.append(f"{s} / {v}")
    if gaps:
        rep.warnings.append(f"{gaps} month(s) are missing inside the observed range of some series. Gaps of up to 2 months "
                            "are interpolated for forecasting (and flagged); longer gaps shorten the usable history.")
    if short:
        rep.warnings.append(f"{len(short)} series have fewer than 24 months and cannot be forecast with model-based methods"
                            + (f" (e.g. {short[0]})." if short else "."))
    med = work.groupby(["state", "seed_type"])["price"].transform("median")
    n_out = int((work["price"] > 20 * med).sum())
    if n_out:
        rep.warnings.append(f"{n_out} price(s) are more than 20x their series median. They were kept; please check them.")

    clean = work[ALL_COLUMNS].sort_values(["state", "seed_type", "date"]).reset_index(drop=True)
    rep.info.append(f"{len(clean):,} valid rows, {clean['state'].nunique()} state(s), {clean['seed_type'].nunique()} seed type(s), "
                    f"{clean['date'].min():%b %Y} to {clean['date'].max():%b %Y}.")
    return clean, rep


def feature_status(df: pd.DataFrame, min_cov: float = 0.8) -> list[dict]:
    """Which dashboard features the loaded data can support, and why not."""
    def cov(c):
        return float(df[c].notna().mean()) if c in df else 0.0
    weather = [c for c in ("rainfall", "temperature") if cov(c) >= min_cov]
    market = [c for c in ("seed_production", "seed_availability", "market_demand") if cov(c) >= min_cov]
    flag = cov("disaster_occurred") >= min_cov
    rows = [
        dict(feature="Price forecasting", enabled=True, needs="date, price",
             note="Always available (24+ months per series needed)."),
        dict(feature="Weather regressors in SARIMAX/XGBoost", enabled=bool(weather), needs="rainfall and/or temperature",
             note="Using: " + ", ".join(weather) if weather else "Add rainfall or temperature columns (80%+ filled)."),
        dict(feature="Price-spike analysis", enabled=True, needs="date, price",
             note="Price-only features always work. Extra features used: " + (", ".join(weather + market + (["disaster flag"] if flag else [])) or "none")),
        dict(feature="Disaster timeline", enabled=flag, needs="disaster_occurred",
             note="Ready." if flag else "Add a disaster_occurred column (1/0)."),
        dict(feature="Disaster-risk model", enabled=bool(flag and weather), needs="disaster_occurred + rainfall/temperature",
             note="Ready (subject to enough disaster events)." if flag and weather else
             "Needs both a disaster flag and weather observations. Disaster dates alone cannot support a forecast."),
    ]
    return rows


def template_csv() -> str:
    """Recommended schema with a few illustrative rows (placeholders, not real data)."""
    rows = [
        ["2024-01-01", "Tamil Nadu", "Paddy", 48.50, 35.2, 27.9, 0, "", 0, 880, 872, 101.5],
        ["2024-02-01", "Tamil Nadu", "Paddy", 49.10, 18.0, 28.6, 0, "", 0, 890, 885, 100.2],
        ["2024-03-01", "Tamil Nadu", "Paddy", 49.80, 22.4, 29.9, 0, "", 0, 905, 899, 102.8],
        ["2024-04-01", "Tamil Nadu", "Paddy", 50.40, 40.1, 31.2, 1, "Heatwave", 2, 910, 862, 104.1],
        ["2024-01-01", "Punjab", "Wheat", 41.20, 28.0, 12.5, 0, "", 0, 790, 785, 99.6],
        ["2024-02-01", "Punjab", "Wheat", 41.60, 31.5, 15.2, 0, "", 0, 800, 794, 100.9],
    ]
    return pd.DataFrame(rows, columns=ALL_COLUMNS).to_csv(index=False)
