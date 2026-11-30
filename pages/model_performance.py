"""Page 5: model performance (forecast comparison and classifiers)."""
import numpy as np
import streamlit as st

from src import services, ui
from src import visualization as viz
from src.config import MIN_TRAIN_MONTHS, WINDOW_MONTHS
from src.disaster_model import FEATURE_LABELS as DIS_LABELS
from src.evaluation import classification_metrics
from src.forecasting import MODEL_NAMES, available_models
from src.spike_detection import FEATURE_LABELS as SPK_LABELS

df = ui.require_data()
ui.page_header("Model performance", "How well each model did on months it had never seen. All tests move forward in time; none are random splits.")
ui.data_banner()
state, seed = ui.series_selector(df)
key = st.session_state.data_key
avail = available_models()
tabs = st.tabs(["Price forecast models", "Disaster-risk model", "Price-spike model"])

# ------------------------------------------------------------------------------------ forecasts
with tabs[0]:
    filled, hist, info = services.cached_prepare(df, key, state, seed)
    c1, c2 = st.columns(2)
    H = c1.select_slider("Forecast horizon being tested (months ahead)", options=[1, 3, 6, 12], value=1, key="perf_h")
    n_orig = c2.slider("Number of rolling origins", 3, 12, 6, key="perf_n")
    has_weather = any(c in df and df[c].notna().mean() >= 0.8 for c in ("rainfall", "temperature"))
    use_exog = st.toggle("Use weather regressors", value=has_weather, disabled=not has_weather, key="perf_exog") and has_weather
    if info.n_eligible < MIN_TRAIN_MONTHS + H:
        ui.empty_state("Not enough history to validate", f"{state} / {seed} has {info.n_eligible} usable consecutive months. "
                       f"Testing a {H}-month-ahead forecast needs at least {MIN_TRAIN_MONTHS + H}. No accuracy figures are shown rather than estimating them.")
    else:
        cand = tuple(m for m in MODEL_NAMES if not avail.get(m))
        v = services.cached_validation(hist, key, state, seed, cand, H, n_orig, WINDOW_MONTHS, use_exog)
        for m in MODEL_NAMES:
            if avail.get(m):
                st.caption(f"{m} skipped: {avail[m]}.")
        if not v.available:
            ui.note("watch", "Validation not possible", v.message or "")
        else:
            p = v.predictions
            ui.note("info", "How these numbers were produced",
                    f"{len(v.origins)} rolling origins from {v.origins[0]:%b %Y} to {v.origins[-1]:%b %Y}. At each origin a model was trained on the latest "
                    f"{min(WINDOW_MONTHS, int(p['n_train'].max()))} months or fewer ending at that origin, then asked for the next {H} month(s). "
                    f"Scored months: {p['target_date'].min():%b %Y} to {p['target_date'].max():%b %Y}. Months that were interpolated are never scored.")
            best = v.summary.iloc[0]
            ui.show_metrics([("Best model (lowest RMSE)", best["Model"], f"{best['Origins']:.0f} origins"),
                             ("MAE", f"{best['MAE']:.2f}", "average absolute error"),
                             ("RMSE", f"{best['RMSE']:.2f}", "penalises large misses"),
                             ("MAPE", f"{best['MAPE_pct']:.1f}%", "average % error")])
            st.write("")
            st.dataframe(v.summary, hide_index=True, width="stretch", column_config={
                "MAE": st.column_config.NumberColumn(format="%.2f"), "RMSE": st.column_config.NumberColumn(format="%.2f"),
                "MAPE_pct": st.column_config.NumberColumn("MAPE %", format="%.1f"), "Failed_folds": "Failed folds"})
            if len(v.origins) < 6:
                st.caption("Few origins were available, so these rankings are noisy. Treat small differences between models as ties.")
            m1, m2 = st.columns(2)
            pick = m1.selectbox("Model to chart", list(v.summary["Model"]), key="perf_model")
            step = m2.select_slider("Steps ahead", options=list(range(1, H + 1)), value=1, key="perf_step") if H > 1 else 1
            st.plotly_chart(viz.actual_vs_predicted(p, pick, step), width="stretch")
            with st.expander("Every scored forecast"):
                st.dataframe(p.sort_values(["model", "origin", "step"]), hide_index=True, width="stretch")
            st.caption("The best model on past data is not guaranteed to be best on future data. A simple seasonal baseline sometimes wins; that is a useful result, not a bug.")

# ------------------------------------------------------------------------------------ disaster
def _class_block(res, thr_key: str, labels: dict, title: str):
    thr = st.slider("Decision threshold (%)", 5, 90, key=thr_key) / 100
    m = classification_metrics(res.test_pred["actual"], res.test_pred["probability"], thr)
    s = res.split
    ui.note("info", "Validation setup", f"Trained on {s['n_train']} rows up to {s['train_end']:%b %Y}; tested on {s['n_test']} later rows "
            f"({s['test_start']:%b %Y} to {s['test_end']:%b %Y}). Test event rate {m['prevalence']:.1%} ({m['positives']} events).")
    ui.show_metrics([("PR-AUC", f"{m['pr_auc']:.2f}", f"chance level = {m['prevalence']:.2f}"),
                     ("Precision", f"{m['precision']:.0%}", "of alerts that were real"),
                     ("Recall", f"{m['recall']:.0%}", "of real events caught"),
                     ("F1-score", f"{m['f1']:.2f}", f"ROC-AUC {m['roc_auc']:.2f}")])
    left, right = st.columns(2)
    left.plotly_chart(viz.confusion_heatmap(m["confusion"], f"Confusion matrix at {thr:.0%}"), width="stretch")
    imp = res.importances.assign(label=lambda d: d["feature"].map(lambda f: labels.get(f, f)))
    right.plotly_chart(viz.importance_bar(imp, "label", "importance", title), width="stretch")
    if not np.isfinite(m["skill_ratio"]) or m["skill_ratio"] < 1.2:
        ui.note("watch", "Little or no skill", "PR-AUC is close to the chance level, so this model should not be relied on for this dataset.")


with tabs[1]:
    h = st.select_slider("Look-ahead window (months)", options=[1, 3, 6], value=3, key="perf_dis_h")
    has_flag = "disaster_occurred" in df and df["disaster_occurred"].notna().mean() >= 0.8
    if not has_flag:
        ui.empty_state("No disaster data", "Add a disaster_occurred column plus rainfall or temperature to evaluate a disaster-risk model.")
    else:
        res = services.cached_disaster(df, key, h)
        if res.status != "ok":
            ui.note("watch", "Model not evaluated", res.message)
        else:
            _class_block(res, "perf_dis_thr", DIS_LABELS, "Disaster-risk indicators")

with tabs[2]:
    t = st.slider("Spike threshold (% monthly rise)", 5, 50, key="spike_threshold_pct")
    res = services.cached_spike(df, key, t / 100, st.session_state.get("spike_model", "Random Forest"))
    if res.status != "ok":
        ui.note("watch", "Model not evaluated", res.message)
    else:
        st.caption(f"Classifier: {res.model_name}. Extra indicators used: {', '.join(SPK_LABELS.get(f, f) for f in res.used_extras) or 'none'}.")
        _class_block(res, "spike_alert_pct", SPK_LABELS, "Price-spike indicators")
