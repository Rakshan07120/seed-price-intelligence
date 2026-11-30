"""Cached wrappers around the modelling code.

Every cached function takes ``data_key`` (a content hash of the loaded data). When data changes
- a new upload, regeneration, or an appended observation - the key changes, so stale forecasts
can never be served. The DataFrame itself is passed as ``_df`` so Streamlit does not re-hash it.
"""
from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from . import disaster_model, evaluation, forecasting, preprocessing, spike_detection


def data_fingerprint(df: pd.DataFrame) -> str:
    h = pd.util.hash_pandas_object(df.reset_index(drop=True), index=False).to_numpy().tobytes()
    return hashlib.md5(h + str(df.shape).encode()).hexdigest()[:16]


@st.cache_data(show_spinner=False, max_entries=128)
def cached_prepare(_df: pd.DataFrame, data_key: str, state: str, seed: str):
    return preprocessing.prepare_series(_df, state, seed)


@st.cache_data(show_spinner="Forecasting…", max_entries=128)
def cached_forecast(_hist: pd.DataFrame, data_key: str, state: str, seed: str, model: str, horizon: int,
                    window: int, use_exog: bool):
    return forecasting.run_forecast(_hist, model, horizon, window=window, use_exog=use_exog)


@st.cache_data(show_spinner="Validating models on past data…", max_entries=64)
def cached_validation(_hist: pd.DataFrame, data_key: str, state: str, seed: str, models: tuple, horizon: int,
                      n_origins: int, window: int, use_exog: bool):
    return evaluation.rolling_origin_validation(_hist, list(models), horizon, n_origins, window, use_exog)


@st.cache_data(show_spinner="Training disaster-risk model…", max_entries=16)
def cached_disaster(_df: pd.DataFrame, data_key: str, horizon: int):
    return disaster_model.train_disaster_model(_df, horizon)


@st.cache_data(show_spinner="Training price-spike model…", max_entries=16)
def cached_spike(_df: pd.DataFrame, data_key: str, threshold: float, model_name: str):
    return spike_detection.train_spike_model(_df, threshold, model_name)


def clear_caches() -> None:
    st.cache_data.clear()
