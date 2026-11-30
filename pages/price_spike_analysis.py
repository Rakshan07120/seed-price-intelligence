"""Page 4: price-spike analysis."""
import pandas as pd
import streamlit as st

from src import services, ui
from src import visualization as viz
from src.evaluation import risk_category
from src.forecasting import HAS_XGBOOST
from src.spike_detection import (explain_series, FEATURE_LABELS, historical_spikes, rule_based_warning, statistical_anomalies)

df = ui.require_data()
ui.page_header("Price spike analysis", "Which seed varieties might jump sharply next month, and what is behind the warning?")
ui.data_banner()
state, seed = ui.series_selector(df)
key = st.session_state.data_key

c1, c2, c3 = st.columns([1.2, 1.2, 1])
thr_pct = c1.slider("Count a rise as a spike at or above (%)", 5, 50, key="spike_threshold_pct", help="Month-over-month price increase.")
alert_pct = c2.slider("Alert when spike probability is above (%)", 5, 90, key="spike_alert_pct")
model_name = c3.radio("Classifier", ["Random Forest"] + (["XGBoost"] if HAS_XGBOOST else []), key="spike_model", horizontal=True)
thr, alert = thr_pct / 100, alert_pct / 100

filled, hist, info = services.cached_prepare(df, key, state, seed)
res = services.cached_spike(df, key, thr, model_name)
spikes = historical_spikes(filled, thr)
anoms = statistical_anomalies(filled)

# ---- alert centre: forecast vs anomaly vs confirmed event --------------------------------------
prob = None
if res.status == "ok":
    cur = res.current[(res.current["state"] == state) & (res.current["seed_type"] == seed)]
    prob = float(cur["probability"].iloc[0]) if len(cur) else None
last_idx = filled.index[-1]
latest_anom = anoms.loc[last_idx] if last_idx in anoms.index else None
recent_events = spikes[spikes.index > last_idx - pd.DateOffset(months=12)]

if prob is not None:
    tone = {"High": "alert", "Moderate": "watch", "Low": "ok"}[risk_category(prob, alert)]
    a = ("Forecast", f"{prob:.0%}", f"Chance of a rise of {thr_pct}%+ next month", tone)
else:
    w = rule_based_warning(filled, thr)
    a = ("Forecast", "Not available", "Rule-based check only (see below)", "watch" if w["level"] == "watch" else "")
b = ("Statistical anomaly", "Yes" if latest_anom is not None else "No",
     (f"Latest change {latest_anom['change']:+.1%} (z = {latest_anom['z_score']:+.1f})" if latest_anom is not None else "Latest change is within its usual range"),
     "watch" if latest_anom is not None else "ok")
cc = ("Confirmed events, last 12 months", str(len(recent_events)), f"Observed rises of {thr_pct}%+ in this series", "alert" if len(recent_events) else "ok")
ui.show_metrics([a, b, cc])
st.write("")
if prob is not None and prob >= alert:
    ui.note("alert", f"Elevated price-spike risk for {seed} in {state}",
            "Recent price movements and the indicators listed under 'Why this estimate' contributed to the model's estimate. "
            "This is a forecast, not a confirmed future event.")
if res.status != "ok":
    ui.note("watch", "No trained probability available", res.message)
    w = rule_based_warning(filled, thr)
    ui.note("watch" if w["level"] == "watch" else "info", "Preliminary rule-based check", w["message"])
if ui.is_synthetic():
    ui.note("info", "Demonstration only", "Spikes in the sample data are simulated, including their links to disasters.")

tabs = st.tabs(["Price changes", "Spike probability", "History", "Why this estimate"])

with tabs[0]:
    st.plotly_chart(viz.change_chart(filled, thr, spikes, anoms), width="stretch")
    chg = filled["price"].pct_change(fill_method=None).dropna() * 100
    ui.show_metrics([("Largest monthly rise", f"{chg.max():+.1f}%", f"in {chg.idxmax():%b %Y}"),
                     ("Typical monthly change", f"{chg.median():+.1f}%", "median"),
                     ("Months at or above threshold", str(len(spikes)), f"of {len(chg)} observed months")])

with tabs[1]:
    if res.status == "ok" and not res.current.empty:
        r = res.current.copy()
        r["category"] = r["probability"].map(lambda p: risk_category(p, alert))
        r["series"] = r["state"] + " / " + r["seed_type"]
        flagged = r[r["probability"] >= alert].sort_values("probability", ascending=False)
        if len(flagged):
            ui.note("alert", f"{len(flagged)} series need a closer look",
                    "Their estimated probability is above your alert threshold: " + ", ".join(flagged["series"].head(6)) + (" and more." if len(flagged) > 6 else "."))
        else:
            ui.note("ok", "No series above the alert threshold", "Lower the threshold to see more of the ranking.")
        st.plotly_chart(viz.risk_bars(r.sort_values("probability").tail(12), "series", "probability", alert,
                                      f"Chance of a {thr_pct}%+ price rise next month (top 12 series)"), width="stretch")
        show = r.sort_values("probability", ascending=False)[["state", "seed_type", "probability", "category", "last_change", "last_price"]]
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            "state": "State", "seed_type": "Variety",
            "probability": st.column_config.ProgressColumn("Spike probability", format="percent", min_value=0, max_value=1),
            "category": "Risk", "last_change": st.column_config.NumberColumn("Last change", format="percent"),
            "last_price": st.column_config.NumberColumn("Last price", format="%.2f")})
    else:
        ui.empty_state("No trained probabilities", res.message or "Not enough labelled spikes to train a classifier.")

with tabs[2]:
    st.markdown("**Confirmed historical events** (observed rises at or above the threshold)")
    if len(spikes):
        ev = spikes.reset_index().rename(columns={"date": "Month", "price": "Price", "change": "Change"})
        if "disaster_prev_month" in ev:
            ev["Disaster recorded the month before"] = ev.pop("disaster_prev_month").map({True: "Yes", False: "No"})
        st.dataframe(ev, hide_index=True, width="stretch", column_config={"Change": st.column_config.NumberColumn(format="percent")})
        if "Disaster recorded the month before" in ev:
            share = (ev["Disaster recorded the month before"] == "Yes").mean()
            st.caption(f"{share:.0%} of these rises followed a recorded disaster. That is an association; other factors may also have contributed, "
                       "and many disasters were not followed by a spike.")
    else:
        st.info("No observed rise reached the threshold in this series.")
    st.markdown("**Statistical anomalies** (changes unusual compared with the previous 12 months)")
    if len(anoms):
        st.dataframe(anoms.reset_index().rename(columns={"date": "Month", "change": "Change", "z_score": "z-score"}), hide_index=True, width="stretch",
                     column_config={"Change": st.column_config.NumberColumn(format="percent"), "z-score": st.column_config.NumberColumn(format="%.1f")})
    else:
        st.info("No anomalies found.")
    st.caption("A forecast is a model estimate for next month. A statistical anomaly is an unusual move that already happened. A confirmed event is an observed rise above your threshold.")

with tabs[3]:
    if res.status == "ok":
        exp = explain_series(res, state, seed)
        if len(exp):
            imp = res.importances.assign(label=lambda d: d["feature"].map(lambda f: FEATURE_LABELS.get(f, f)))
            st.plotly_chart(viz.importance_bar(imp, "label", "importance", "Indicators the model relies on (held-out months)"), width="stretch")
            st.markdown(f"**Current readings for {seed} in {state}**")
            st.dataframe(exp, hide_index=True, width="stretch", column_config={
                "feature": "Indicator", "current": st.column_config.NumberColumn("Now", format="%.3f"),
                "typical_median": st.column_config.NumberColumn("Typical", format="%.3f"), "typical_range": "Usual range",
                "importance": st.column_config.NumberColumn("Model weight", format="%.3f"), "reading": "Compared with usual"})
            up = exp[(exp["reading"] != "typical") & (exp["importance"] > 0)].head(3)
            if len(up):
                st.write("Indicators that stand out and carry weight in the model: " + "; ".join(f"{r.feature.lower()} is {r.reading}" for r in up.itertuples()) + ".")
        ui.note("info", "Association, not cause", "The model finds patterns that preceded price jumps in the past. A disaster or weather anomaly appearing alongside a "
                "price rise does not prove it caused the rise.")
        with st.expander("Validation and limits"):
            st.write(f"Trained on {res.split['n_train']} series-months up to {res.split['train_end']:%b %Y}; tested on {res.split['n_test']} later series-months "
                     f"({res.split['test_start']:%b %Y} to {res.split['test_end']:%b %Y}). Features use only information available at the prediction month. "
                     f"Extra indicators used: {', '.join(FEATURE_LABELS.get(f, f) for f in res.used_extras) or 'none (price history only)'}.")
    else:
        ui.empty_state("No model explanation", "A trained classifier is needed to show feature importance.")
