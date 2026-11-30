"""Page 3: disaster risk (weather-related)."""
import pandas as pd
import streamlit as st

from src import services, ui
from src import visualization as viz
from src.data_generator import NO_DISASTER
from src.disaster_model import FEATURE_LABELS, state_panel
from src.evaluation import classification_metrics, risk_category

df = ui.require_data()
ui.page_header("Disaster risk", "How likely is a weather-related disaster in the coming months, and what has happened before?")
ui.data_banner()
state, _ = ui.series_selector(df, seed=False)
key = st.session_state.data_key

has_flag = "disaster_occurred" in df and df["disaster_occurred"].notna().mean() >= 0.8
has_weather = any(c in df and df[c].notna().mean() >= 0.8 for c in ("rainfall", "temperature"))
panels = state_panel(df)
g = panels[state]

c1, c2 = st.columns(2)
horizon = c1.select_slider("Look-ahead window (months)", options=[1, 3, 6], value=3, key="dr_h",
                           help="The model estimates the chance of at least one disaster in this many months.")
alert_pct = c2.slider("Alert when risk is above (%)", 5, 90, key="disaster_alert_pct")
thr = alert_pct / 100

res = services.cached_disaster(df, key, horizon) if (has_flag and has_weather) else None
tabs = st.tabs(["Risk estimate", "Weather trends", "Disaster timeline", "State comparison", "Indicators and limits"])

with tabs[0]:
    if not has_flag:
        ui.empty_state("Disaster records needed", "Add a disaster_occurred column (1/0 per month) to your CSV to enable this page. "
                       "A rainfall or temperature column is also needed for risk estimates.")
    elif not has_weather:
        ui.empty_state("Weather data needed for a risk estimate",
                       "Your data lists disaster months but no rainfall or temperature. Disaster dates alone cannot forecast future disasters, "
                       "so no estimate is shown. The Disaster timeline tab still works.")
    elif res.status != "ok":
        ui.note("watch", "No trained estimate available", res.message)
    else:
        row = res.current[res.current["state"] == state]
        m = classification_metrics(res.test_pred["actual"], res.test_pred["probability"], thr)
        if row.empty:
            ui.note("watch", "No current estimate for this state", "Recent weather observations are missing, so features cannot be computed.")
        else:
            p = float(row["probability"].iloc[0])
            cat = risk_category(p, thr)
            tone = {"High": "alert", "Moderate": "watch", "Low": "ok"}[cat]
            skill = m["skill_ratio"]
            skill_txt = ("clearly better than chance" if skill >= 2 else "modestly better than chance" if skill >= 1.2 else "no better than chance")
            ui.show_metrics([
                (f"Chance of a disaster in next {horizon} month(s)", f"{p:.0%}", f"Based on weather up to {row['date'].iloc[0]:%b %Y}", tone),
                ("Risk category", cat, f"Alert threshold {alert_pct}%", tone),
                ("Historical frequency", f"{res.base_rate:.0%}", f"of months were followed by a disaster within {horizon} month(s)"),
                ("Model skill on held-out months", f"{m['pr_auc']:.2f} PR-AUC", f"{skill_txt} (event rate {m['prevalence']:.0%})"),
            ])
            if p >= thr:
                ui.note("alert", f"Elevated disaster risk in {state}",
                        "Recent rainfall, temperature and disaster history pushed the model's estimate above your alert threshold. "
                        "This is a statistical forecast, not a confirmed or predicted specific event.")
            if skill < 1.2:
                ui.note("watch", "Low predictive skill", "On months held out from training, this model did about as well as always guessing the historical rate. "
                        "Do not rely on the percentage above.")
            if ui.is_synthetic():
                ui.note("info", "Demonstration only", "These risk figures come from simulated data and say nothing about real-world weather risk.")
            with st.expander("How this was validated"):
                s = res.split
                st.write(f"Trained on {s['n_train']} state-months ({s['train_start']:%b %Y} to {s['train_end']:%b %Y}) and tested on {s['n_test']} later "
                         f"state-months ({s['test_start']:%b %Y} to {s['test_end']:%b %Y}). The last {s['purge_months']} month(s) before the test period were removed "
                         "from training so labels cannot overlap. Class imbalance is handled with balanced class weights, then probabilities are rescaled to the real event rate.")
                st.write(f"At the {alert_pct}% alert threshold: precision {m['precision']:.0%}, recall {m['recall']:.0%}, F1 {m['f1']:.2f}, ROC-AUC {m['roc_auc']:.2f}.")

with tabs[1]:
    if has_weather:
        st.plotly_chart(viz.weather_chart(g, state), width="stretch")
        col = "rainfall" if "rainfall" in g and g["rainfall"].notna().any() else "temperature"
        st.plotly_chart(viz.seasonal_profile(g, col, f"Typical {col} by month in {state}"), width="stretch")
    else:
        ui.empty_state("No weather columns", "Add rainfall (mm) and/or temperature (°C) to see weather trends here.")

with tabs[2]:
    if has_flag:
        ev = []
        for s_name, pg in panels.items():
            e = pg[pg["disaster_occurred"] == 1].copy()
            e["state"] = s_name
            ev.append(e)
        ev = pd.concat(ev)
        if ev.empty:
            ui.empty_state("No disasters recorded", "The dataset has a disaster column, but no month is flagged.")
        else:
            ev["disaster_type"] = ev["disaster_type"].fillna("Unspecified")
            if "disaster_severity" not in ev:
                ev["disaster_severity"] = 1
            st.plotly_chart(viz.disaster_timeline(ev), width="stretch")
            summ = ev.groupby(["state", "disaster_type"]).size().unstack(fill_value=0)
            summ["Total"] = summ.sum(axis=1)
            st.markdown("**Events by state and type**")
            st.dataframe(summ, width="stretch")
            sel = ev[ev["state"] == state].reset_index()[["date", "disaster_type", "disaster_severity"]].sort_values("date", ascending=False)
            st.markdown(f"**Recorded events in {state}**")
            st.dataframe(sel, hide_index=True, width="stretch")
    else:
        ui.empty_state("No disaster flags", "Add a disaster_occurred column to see the historical timeline.")

with tabs[3]:
    freq = pd.DataFrame({"state": list(panels), "freq": [float((pg["disaster_occurred"] == 1).sum() / max(pg["disaster_occurred"].notna().sum(), 1))
                                                         for pg in panels.values()]}) if has_flag else pd.DataFrame()
    if res is not None and res.status == "ok" and not res.current.empty:
        st.plotly_chart(viz.risk_bars(res.current, "state", "probability", thr, f"Estimated chance of a disaster in the next {horizon} month(s)"), width="stretch")
    elif has_flag:
        ui.note("info", "Showing history only", "A trained risk estimate is not available for this dataset, so only historical frequency is compared.")
    if len(freq):
        st.plotly_chart(viz.risk_bars(freq, "state", "freq", 2.0, "Share of recorded months with a disaster (history)"), width="stretch")
    elif not has_flag:
        ui.empty_state("Nothing to compare", "State comparisons need disaster records.")

with tabs[4]:
    if res is not None and res.status == "ok" and len(res.importances):
        imp = res.importances.assign(label=lambda d: d["feature"].map(lambda f: FEATURE_LABELS.get(f, f)))
        st.plotly_chart(viz.importance_bar(imp, "label", "importance", "Indicators the model relied on (held-out months)"), width="stretch")
    st.markdown("**What the indicators mean**")
    st.markdown(
        "- **Rainfall vs. normal**: this month's rainfall compared with the average for the same calendar month in earlier years. Very high values are linked with floods, very low with drought.\n"
        "- **Temperature anomaly**: how much warmer or cooler than usual for the month. Persistent warm anomalies raise heatwave risk.\n"
        "- **Recent disasters**: counts and severity over the last 3 and 12 months. Disasters tend to cluster.\n"
        "- **Season**: calendar position, since monsoon, cyclone and heat seasons are predictable.")
    ui.note("watch", "Limits of this estimate",
            "It is a statistical probability learned from past weather and disaster records. It cannot predict specific events, will miss some disasters, "
            "and can raise false alarms. An association between indicators and disasters is not proof of cause. "
            "Use official meteorological warnings for operational decisions.")
