"""Shared constants. Keeping them in one place makes the pipeline easy to audit."""
from __future__ import annotations

WINDOW_MONTHS = 36          # rolling training window (latest N eligible months)
MIN_TRAIN_MONTHS = 24       # below this, model-based forecasts are refused
MAX_GAP_FILL = 2            # interpolate at most this many consecutive missing months
RANDOM_SEED = 42

REQUIRED_COLUMNS = ["date", "price"]
RECOMMENDED_COLUMNS = ["state", "seed_type"]
OPTIONAL_COLUMNS = [
    "rainfall", "temperature", "disaster_occurred", "disaster_type",
    "disaster_severity", "seed_production", "seed_availability", "market_demand",
]
ALL_COLUMNS = ["date", "state", "seed_type", "price"] + OPTIONAL_COLUMNS
EXTRA_NUMERIC = ["rainfall", "temperature", "seed_production", "seed_availability", "market_demand"]

# column -> (level, description, used by)
COLUMN_HELP = {
    "date": ("Required", "Observation month, e.g. 2024-03 or 2024-03-01", "Everything"),
    "price": ("Required", "Seed price per unit, positive number", "Forecasting, price spikes"),
    "state": ("Recommended", "State name. If absent, all rows form one series labelled All", "Separate forecasts per state"),
    "seed_type": ("Recommended", "Seed variety. If absent, all rows form one series labelled All", "Separate forecasts per variety"),
    "rainfall": ("Optional", "Monthly rainfall in mm", "Weather regressors, disaster risk, spike features"),
    "temperature": ("Optional", "Mean monthly temperature in °C", "Weather regressors, disaster risk, spike features"),
    "disaster_occurred": ("Optional", "1/0 (or yes/no) flag for a weather-related disaster in that month", "Disaster risk, disaster timeline, spike features"),
    "disaster_type": ("Optional", "Flood, drought, cyclone, heatwave...", "Disaster timeline"),
    "disaster_severity": ("Optional", "Numeric severity, e.g. 1 (minor) to 5 (severe)", "Disaster timeline, spike features"),
    "seed_production": ("Optional", "Seed production volume", "Spike features"),
    "seed_availability": ("Optional", "Seed availability / stock volume", "Spike features"),
    "market_demand": ("Optional", "Market demand index or volume", "Spike features"),
}

PALETTE = {
    "forest": "#1F4D3A", "forest_dark": "#143528", "moss": "#4F7942", "sage": "#A9C3A1",
    "cream": "#F7F3E8", "cream_dark": "#EDE7D3", "wheat": "#D2A94B", "ink": "#1E2A22",
    "muted": "#6B7568", "alert": "#A8403A", "watch": "#C58B1E", "ok": "#4F7942",
}
