"""Synthetic demonstration data generator.

IMPORTANT: everything produced here is SIMULATED. It is not actual market data and
must never be presented as a genuine agricultural market prediction.

The generator is fully reproducible: the same ``seed`` always yields the same data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ALL_COLUMNS, RANDOM_SEED

SYNTHETIC_LABEL = "Synthetic demonstration data, not actual market data"
NO_DISASTER = "No disaster"

STATE_PROFILES = {
    "Tamil Nadu":     dict(rain_base=30, rain_amp=170, rain_peak=11, rain_w=1.6, t_mean=28.8, t_amp=2.6,  t_peak=5, coastal=True,  mult=1.00),
    "Punjab":         dict(rain_base=18, rain_amp=170, rain_peak=7,  rain_w=1.4, t_mean=23.5, t_amp=11.0, t_peak=6, coastal=False, mult=0.95),
    "Maharashtra":    dict(rain_base=12, rain_amp=250, rain_peak=7,  rain_w=1.5, t_mean=26.5, t_amp=4.5,  t_peak=5, coastal=True,  mult=1.05),
    "Andhra Pradesh": dict(rain_base=22, rain_amp=140, rain_peak=10, rain_w=2.0, t_mean=29.0, t_amp=3.5,  t_peak=5, coastal=True,  mult=1.02),
    "West Bengal":    dict(rain_base=25, rain_amp=300, rain_peak=7,  rain_w=1.8, t_mean=26.0, t_amp=4.5,  t_peak=5, coastal=True,  mult=0.98),
}
SEED_PROFILES = {
    "Paddy":  dict(base=48.0,  growth=0.045, amp=0.07, peak=5,  sens=1.0, prod=900),
    "Wheat":  dict(base=42.0,  growth=0.040, amp=0.06, peak=10, sens=0.7, prod=800),
    "Cotton": dict(base=130.0, growth=0.050, amp=0.09, peak=4,  sens=1.2, prod=300),
    "Maize":  dict(base=85.0,  growth=0.035, amp=0.08, peak=6,  sens=0.9, prod=500),
}
DISASTER_RATE_SCALE = 1.3


def _circular_gauss(month: np.ndarray, peak: float, width: float) -> np.ndarray:
    d = np.abs(month - peak)
    d = np.minimum(d, 12 - d)
    return np.exp(-(d ** 2) / (2 * width ** 2))


def _ar1(rng: np.random.Generator, n: int, phi: float, sd: float) -> np.ndarray:
    x = np.zeros(n)
    for i in range(n):
        x[i] = (phi * x[i - 1] if i else 0.0) + rng.normal(0, sd)
    return x


def _state_weather_and_disasters(rng, p, months):
    n = len(months)
    zr = _ar1(rng, n, 0.6, 0.80)   # persistent rainfall anomaly (unit variance)
    zt = _ar1(rng, n, 0.6, 0.80)   # persistent temperature anomaly
    clim = p["rain_base"] + p["rain_amp"] * _circular_gauss(months, p["rain_peak"], p["rain_w"])
    rain = np.clip(clim * np.exp(0.40 * zr), 0, None)
    temp = p["t_mean"] + p["t_amp"] * np.cos(2 * np.pi * (months - p["t_peak"]) / 12) + 1.2 * zt

    occurred = np.zeros(n, dtype=int)
    dtype = np.array([NO_DISASTER] * n, dtype=object)
    severity = np.zeros(n, dtype=int)
    names = ["Flood", "Drought", "Heatwave", "Cyclone"]
    for i in range(n):
        m = months[i]
        zr_avg = (zr[i] + (zr[i - 1] if i else 0.0)) / 2
        probs = np.array([
            0.004 + 0.30 * np.clip((zr_avg - 0.5) / 1.0, 0, 1),
            (0.003 + 0.22 * np.clip((-zr_avg - 0.4) / 1.0, 0, 1)) * (1.0 if m in (2, 3, 4, 5, 6) else 0.4),
            (0.002 + 0.22 * np.clip((zt[i] - 0.6) / 1.0, 0, 1)) * (1.0 if m in (3, 4, 5, 6) else 0.0),
            0.04 if (p["coastal"] and m in (4, 5, 10, 11, 12)) else 0.0,
        ]) * DISASTER_RATE_SCALE
        p_any = 1 - np.prod(1 - probs)
        if rng.random() < p_any:
            k = rng.choice(4, p=probs / probs.sum())
            intensity = [abs(zr_avg), abs(zr_avg), max(zt[i], 0), 1.0][k]
            sev = int(np.clip(round(1 + min(intensity, 3) + rng.integers(0, 3) - 1), 1, 5))
            occurred[i], dtype[i], severity[i] = 1, names[k], sev
    return rain, temp, occurred, dtype, severity


def generate_synthetic_data(seed: int = RANDOM_SEED, start: str = "2016-01-01", n_months: int = 120) -> pd.DataFrame:
    """Return a monthly panel (state x seed_type) using the standard application schema."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_months, freq="MS")
    months = dates.month.to_numpy()
    t_years = np.arange(n_months) / 12
    frames = []

    for state, sp in STATE_PROFILES.items():
        rain, temp, occ, dtyp, sev = _state_weather_and_disasters(rng, sp, months)
        for seed_name, vp in SEED_PROFILES.items():
            growth = vp["growth"] + rng.normal(0, 0.005)
            trend = (1 + growth) ** t_years
            seas = 1 + vp["amp"] * np.cos(2 * np.pi * (months - vp["peak"]) / 12)
            noise = _ar1(rng, n_months, 0.45, 0.017)

            shock = np.zeros(n_months)
            for i in range(n_months):
                new = 0.0
                # A disaster disrupts supply in month i-1; the price response (if any) arrives in month i.
                if i > 0 and occ[i - 1]:
                    p_spike = np.clip(0.12 + 0.12 * sev[i - 1], 0, 0.85) * vp["sens"]
                    if rng.random() < p_spike:
                        new += rng.uniform(0.13, 0.26) + 0.02 * sev[i - 1]
                if rng.random() < 0.006:          # occasional unexplained demand shock
                    new += rng.uniform(0.12, 0.22)
                shock[i] = (0.5 * shock[i - 1] if i else 0.0) + new

            price = vp["base"] * sp["mult"] * trend * seas * (1 + noise) * (1 + shock)

            production = vp["prod"] * (1 + 0.15 * np.cos(2 * np.pi * (months - (vp["peak"] - 2)) / 12)) * (1 + rng.normal(0, 0.04, n_months))
            availability = production * (1 - 0.05 * sev * occ) * (1 + rng.normal(0, 0.03, n_months))
            demand = 100 * (1 + 0.12 * np.cos(2 * np.pi * (months - vp["peak"]) / 12)) * (1.02 ** t_years) * (1 + rng.normal(0, 0.03, n_months))

            frames.append(pd.DataFrame({
                "date": dates, "state": state, "seed_type": seed_name,
                "price": np.round(price, 2),
                "rainfall": np.round(rain, 1), "temperature": np.round(temp, 1),
                "disaster_occurred": occ, "disaster_type": dtyp, "disaster_severity": sev,
                "seed_production": np.round(production, 1),
                "seed_availability": np.round(availability, 1),
                "market_demand": np.round(demand, 1),
            }))

    out = pd.concat(frames, ignore_index=True)
    return out[ALL_COLUMNS].sort_values(["state", "seed_type", "date"]).reset_index(drop=True)
