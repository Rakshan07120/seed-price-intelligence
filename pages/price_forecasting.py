"""Page 2: price forecasting (next month / next 12 months)."""
import numpy as np
import pandas as pd
import streamlit as st

from src import services, ui
from src import visualization as viz
from src.config import MIN_TRAIN_MONTHS, WINDOW_MONTHS
from src.forecasting import MODEL_NAMES, available_models
from src.preprocessing import describe_window, training_window

df = ui.require_data()
ui.page_header("Price forecasting", "Every forecast is trained on the latest 36 months of this series and nothing else.")
ui.data_banner()
state, seed = ui.series_selector(df)
key = st.session_state.data_key
avail = available_models()
has_weather = any(c in df and df[c].notna().mean() >= 0.8 for c in ("rainfall", "temperature"))

c1, c2, c3 = st.columns([1.1, 1.3, 1.2])
mode = c1.radio("Forecast mode", ["Next month", "Next 12 months"], key="fc_mode")
model_choice = c2.selectbox("Model", ["Auto (best on past data)"] + MODEL_NAMES, key="fc_model",
                            format_func=lambda m: f"{m} (unavailable)" if avail.get(m) else m)
use_exog = c3.toggle("Use weather regressors", value=has_weather, disabled=not has_weather, key="fc_exog",
                     help="Adds rainfall/temperature to SARIMAX and XGBoost. Future weather is unknown, so each future month assumes its "
                          "average within the training window.") and has_weather
if not has_weather:
    c3.caption("No rainfall or temperature in this dataset.")
horizon = 1 if mode == "Next month" else 12

filled, hist, info = services.cached_prepare(df, key, state, seed)
if info.n_eligible < MIN_TRAIN_MONTHS:
    ui.empty_state("Not enough consecutive history", f"{state} / {seed} has {info.n_eligible} usable consecutive months. "
                   f"At least {MIN_TRAIN_MONTHS} are needed. Gaps longer than 2 months break the history; only months after the last long gap count.")
    st.stop()

win = training_window(hist)
wd = describe_window(win)
older = info.n_eligible - wd["n_months"]
msg = (f"{wd['start']:%b %Y} to {wd['end']:%b %Y}, {wd['n_months']} months. "
       + (f"{older} earlier months are shown on the chart but not used for fitting. " if older > 0 else
          f"Only {wd['n_months']} months are available, so all of them are used (the window is capped at {WINDOW_MONTHS}). ")
       + (f"{wd['n_imputed']} short gap month(s) in the window were linearly interpolated. " if wd["n_imputed"] else "")
       + (f"A gap longer than 2 months earlier in the data means only months after {info.eligible_start:%b %Y} are eligible. " if info.n_unfilled else "")
       + (f"{info.n_duplicate_months} month(s) had duplicate records and were averaged." if info.n_duplicate_months else ""))
ui.note("info", "Training window", msg)

# ---- choose the model ---------------------------------------------------------------------------
chosen, validation = model_choice, None
if model_choice.startswith("Auto"):
    cand = tuple(m for m in MODEL_NAMES if not avail.get(m))
    for h in dict.fromkeys([horizon, 1]):
        validation = services.cached_validation(hist, key, state, seed, cand, h, 6, WINDOW_MONTHS, use_exog)
        if validation.available:
            break
    if validation is not None and validation.available:
        chosen = validation.best_model
        r = validation.summary.iloc[0]
        ui.note("ok", f"Auto-selected: {chosen}",
                f"Lowest error (RMSE {r['RMSE']:.2f}) in {int(r['Origins'])} rolling past forecasts, {validation.horizon}-month-ahead. "
                "Not guaranteed to stay best in future.")
    else:
        chosen = "Seasonal Naive"
        ui.note("watch", "No validation possible", (validation.message if validation else "") + " Falling back to the seasonal-naive baseline.")
elif avail.get(model_choice):
    ui.note("watch", f"{model_choice} is unavailable", f"{avail[model_choice]}. Showing the seasonal-naive baseline instead.")
    chosen = "Seasonal Naive"

try:
    fc = services.cached_forecast(hist, key, state, seed, chosen, horizon, WINDOW_MONTHS, use_exog)
except Exception as exc:  # noqa: BLE001 - never crash the dashboard on a model failure
    ui.note("watch", f"{chosen} could not be fitted", f"{exc}. Showing the seasonal-naive baseline instead.")
    fc = services.cached_forecast(hist, key, state, seed, "Seasonal Naive", horizon, WINDOW_MONTHS, False)

# ---- results ------------------------------------------------------------------------------------
last_price = float(hist["price"].iloc[-1])
nxt = float(fc.mean[0])
chg = nxt / last_price - 1
iv = f"95% interval {fc.lower[0]:,.2f} – {fc.upper[0]:,.2f}" if fc.lower is not None else "No interval for this model"
if horizon == 1:
    ui.show_metrics([
        (f"Predicted price, {fc.dates[0]:%B %Y}", ui.fmt_price(nxt), iv),
        ("Change vs last observed", f"{chg:+.1%}", f"Last observed {ui.fmt_price(last_price)} in {hist.index[-1]:%b %Y}"),
        ("Model", fc.model, f"Trained on {fc.n_train} months"),
        ("Forecast origin", f"{fc.train_end:%b %Y}", "Latest month used for training"),
    ])
else:
    ui.show_metrics([
        (f"Next month ({fc.dates[0]:%b %Y})", ui.fmt_price(nxt), iv),
        (f"In 12 months ({fc.dates[-1]:%b %Y})", ui.fmt_price(float(fc.mean[-1])), f"{fc.mean[-1] / last_price - 1:+.1%} vs last observed"),
        ("12-month average", ui.fmt_price(float(fc.mean.mean())), f"Range {fc.mean.min():,.2f} – {fc.mean.max():,.2f}"),
        ("Model", fc.model, f"Trained on {fc.n_train} months"),
    ])
st.write("")
st.plotly_chart(viz.forecast_chart(filled, win.index[0], win.index[-1], fc, f"{seed} in {state}: {mode.lower()} forecast"), width="stretch")

if horizon == 12:
    ui.note("info", "Read far-ahead months with caution", "Each step ahead compounds error, so intervals widen and later months are less reliable than the first.")
    tbl = fc.to_frame()
    tbl["change_vs_last_%"] = (tbl["forecast"] / last_price - 1) * 100
    tbl["month"] = tbl["date"].dt.strftime("%b %Y")
    st.dataframe(tbl[["month", "forecast", "lower_95", "upper_95", "change_vs_last_%"]], hide_index=True, width="stretch",
                 column_config={"forecast": st.column_config.NumberColumn("Forecast", format="%.2f"),
                                "lower_95": st.column_config.NumberColumn("Lower 95%", format="%.2f"),
                                "upper_95": st.column_config.NumberColumn("Upper 95%", format="%.2f"),
                                "change_vs_last_%": st.column_config.NumberColumn("Change vs last", format="%+.1f%%"), "month": "Month"})
for n in fc.notes:
    st.caption(n)

out = fc.to_frame().assign(state=state, seed_type=seed, model=fc.model, training_start=fc.train_start.date(),
                           training_end=fc.train_end.date(), training_months=fc.n_train,
                           data_source=("synthetic demonstration data" if ui.is_synthetic() else "uploaded data"))
st.download_button("Download forecast (CSV)", out.to_csv(index=False).encode(), f"forecast_{state}_{seed}_{horizon}m.csv".replace(" ", "_"), "text/csv")

# ---- reliability --------------------------------------------------------------------------------
with st.expander("How did the models do on past data?"):
    cand = tuple(m for m in MODEL_NAMES if not avail.get(m))
    v = validation
    if v is None or not v.available:
        for h in dict.fromkeys([horizon, 1]):
            v = services.cached_validation(hist, key, state, seed, cand, h, 6, WINDOW_MONTHS, use_exog)
            if v.available:
                break
    if v is not None and v.available:
        st.caption(f"{v.horizon}-month-ahead forecasts from {len(v.origins)} rolling origins ({v.origins[0]:%b %Y} to {v.origins[-1]:%b %Y}). "
                   "Each fold trained only on months up to its origin.")
        st.dataframe(v.summary, hide_index=True, width="stretch",
                     column_config={"MAE": st.column_config.NumberColumn(format="%.2f"), "RMSE": st.column_config.NumberColumn(format="%.2f"),
                                    "MAPE_pct": st.column_config.NumberColumn("MAPE %", format="%.1f")})
        st.caption("See Model Performance for charts and details.")
    else:
        st.info(v.message if v else "Not enough history to evaluate models on past data, so no accuracy figures are shown.")

# ---- update data --------------------------------------------------------------------------------
with st.expander("Add a new monthly observation and retrain"):
    next_month = filled.index[-1] + pd.offsets.MonthBegin(1)
    st.write(f"Next month to add for **{state} / {seed}**: {next_month:%B %Y}. The training window moves forward by one month.")
    with st.form("add_obs", clear_on_submit=True):
        p_in = st.number_input("Observed price", min_value=0.0, value=None, placeholder="e.g. 52.40")
        r_in = st.number_input("Rainfall in mm (optional)", min_value=0.0, value=None)
        t_in = st.number_input("Temperature in °C (optional)", value=None)
        go = st.form_submit_button("Add and retrain")
    if go:
        if not p_in or p_in <= 0:
            st.error("Enter a positive price.")
        else:
            row = {c: np.nan for c in df.columns}
            row.update(date=next_month, state=state, seed_type=seed, price=float(p_in))
            if r_in is not None:
                row["rainfall"] = float(r_in)
            if t_in is not None:
                row["temperature"] = float(t_in)
            ui.update_data(pd.concat([df, pd.DataFrame([row])], ignore_index=True))
            st.session_state.user_added += 1
            st.rerun()
    if st.button("Clear cached results and retrain"):
        services.clear_caches()
        st.rerun()
