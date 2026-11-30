"""Home page: data selection (sample or upload) and orientation."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from . import ui
from .config import ALL_COLUMNS, COLUMN_HELP, PALETTE
from .data_generator import SYNTHETIC_LABEL, generate_synthetic_data
from .data_loader import apply_mapping, detect_columns, feature_status, read_csv_bytes, template_csv

NONE_OPT = "— not in my file —"
MAX_UPLOAD_MB = 50


def _summary_cards(df: pd.DataFrame) -> None:
    ui.show_metrics([
        ("Rows", f"{len(df):,}", "monthly records"),
        ("States", str(df["state"].nunique()), ", ".join(sorted(df["state"].unique())[:3]) + ("…" if df["state"].nunique() > 3 else "")),
        ("Seed varieties", str(df["seed_type"].nunique()), ", ".join(sorted(df["seed_type"].unique())[:3]) + ("…" if df["seed_type"].nunique() > 3 else "")),
        ("Period", f"{df['date'].min():%b %Y} – {df['date'].max():%b %Y}", f"{df['date'].nunique()} distinct months"),
    ])


def _sample_panel() -> None:
    st.markdown("### Sample data")
    ui.note("watch", "Synthetic demonstration data", f"{SYNTHETIC_LABEL}. It exists so you can try every feature without uploading anything. "
            "Nothing generated here should be read as a real agricultural market prediction.")
    c1, c2 = st.columns([1, 1])
    seed = c1.number_input("Random seed (same seed = same data)", min_value=0, max_value=99999, value=int(st.session_state.synthetic_seed), step=1)
    c2.write("")
    c2.write("")
    if c2.button("Regenerate sample data", width="stretch"):
        st.session_state.synthetic_seed = int(seed)
        ui.set_data(generate_synthetic_data(int(seed)), "synthetic", f"Synthetic (seed {int(seed)})")
        st.rerun()
    if st.session_state.source != "synthetic":
        ui.set_data(generate_synthetic_data(int(st.session_state.synthetic_seed)), "synthetic", f"Synthetic (seed {int(st.session_state.synthetic_seed)})")
        st.rerun()
    df = st.session_state.df
    _summary_cards(df)
    st.write("")
    avg = df.groupby(["date", "seed_type"], as_index=False)["price"].mean()
    fig = px.line(avg, x="date", y="price", color="seed_type", title="Average price by seed variety (synthetic)",
                  color_discrete_sequence=[PALETTE["forest"], PALETTE["wheat"], PALETTE["moss"], "#2F6F9F"])
    fig.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,253,246,.9)", margin=dict(l=10, r=10, t=50, b=10),
                      legend_title_text="")
    st.plotly_chart(fig, width="stretch")
    st.download_button("Download this sample dataset (CSV)", df.to_csv(index=False).encode(), "synthetic_seed_data.csv", "text/csv")
    ui.note("ok", "Ready to explore", "Use the sidebar to open Price Forecasting, Disaster Risk, Price Spike Analysis or Model Performance.")


def _upload_panel() -> None:
    st.markdown("### Upload your data")
    with st.expander("Which columns do I need?", expanded=False):
        guide = pd.DataFrame([(k, *COLUMN_HELP[k]) for k in ALL_COLUMNS], columns=["Column", "Level", "What it holds", "Used for"])
        st.dataframe(guide, hide_index=True, width="stretch")
        st.caption("Only date and price are required. Missing optional columns simply switch off the features that depend on them.")
    st.download_button("Download CSV template", template_csv().encode(), "seed_data_template.csv", "text/csv",
                       help="Recommended schema with a few placeholder rows")
    up = st.file_uploader("Choose a CSV file", type=["csv"], help=f"Up to {MAX_UPLOAD_MB} MB")
    if up is None:
        ui.empty_state("No file yet", "Upload a monthly seed-price CSV. You will preview it and map your columns before anything is used.")
        return
    data = up.getvalue()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"The file is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller extract.")
        return
    raw, err = read_csv_bytes(data)
    if err:
        st.error(err)
        return
    sig = f"{up.name}-{len(data)}"
    detected = detect_columns(list(raw.columns))
    if st.session_state.get("upload_sig") != sig:
        st.session_state.upload_sig = sig
        for f in ALL_COLUMNS:
            st.session_state[f"map_{f}"] = detected.get(f) or NONE_OPT
    st.markdown("**Preview**")
    st.caption(f"{up.name}: {raw.shape[0]:,} rows × {raw.shape[1]} columns")
    st.dataframe(raw.head(10), width="stretch")

    st.markdown("**Match your columns to the fields the app uses**")
    st.caption("We guessed from the column names. Change any dropdown that looks wrong.")
    options = [NONE_OPT] + list(raw.columns)
    mapping = {}
    cols = st.columns(3)
    for i, f in enumerate(ALL_COLUMNS):
        level = COLUMN_HELP[f][0]
        label = f"{f} ({level.lower()})"
        cur = st.session_state.get(f"map_{f}", NONE_OPT)
        if cur not in options:
            st.session_state[f"map_{f}"] = NONE_OPT
        sel = cols[i % 3].selectbox(label, options, key=f"map_{f}", help=COLUMN_HELP[f][1])
        mapping[f] = None if sel == NONE_OPT else sel
    o1, o2 = st.columns(2)
    dayfirst = o1.checkbox("Dates are day-first (DD/MM/YYYY)", value=False)
    blank0 = o2.checkbox("Treat blank disaster flags as 'no disaster'", value=False,
                         help="Leave off unless you know blanks mean no event. Otherwise blanks stay unknown.")
    if st.button("Validate and use this data", type="primary"):
        clean, rep = apply_mapping(raw, mapping, dayfirst=dayfirst, blank_disaster_as_zero=blank0)
        st.session_state.last_report = rep
        if rep.ok and clean is not None:
            ui.set_data(clean, "uploaded", up.name)
            st.rerun()
    rep = st.session_state.get("last_report")
    if rep is not None and st.session_state.get("upload_sig") == sig:
        for m in rep.errors:
            st.error(m)
        for m in rep.warnings:
            st.warning(m)
        for m in rep.info:
            st.info(m)
        if len(rep.dropped):
            with st.expander(f"Rows that were dropped ({len(rep.dropped)})"):
                st.dataframe(rep.dropped.rename(columns={"_line": "csv_line", "_reason": "reason"}).head(200), hide_index=True, width="stretch")
    if st.session_state.source == "uploaded":
        st.success(f"Using {st.session_state.source_name}. Open any page from the sidebar.")
        _summary_cards(st.session_state.df)
        st.markdown("**What your data supports**")
        fs = pd.DataFrame(feature_status(st.session_state.df))
        fs["Status"] = fs["enabled"].map({True: "Available", False: "Needs more data"})
        st.dataframe(fs[["feature", "Status", "needs", "note"]].rename(columns={"feature": "Feature", "needs": "Needs", "note": "Notes"}),
                     hide_index=True, width="stretch")


def render_home() -> None:
    ui.hero("Know what seeds will cost next season, and what could disrupt it",
            "Monthly seed price forecasts for Indian states and varieties, with weather-disaster risk and price-spike early warnings. "
            "Every model is trained on the latest three years only.")
    ui.data_banner()
    st.markdown("### Start with your data")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="choice"><h3>Explore with sample data</h3><p>Simulated prices, weather and disasters for 5 states and 4 seed varieties over 10 years. '
                    'Nothing to configure.</p></div>', unsafe_allow_html=True)
        if st.button("Explore with Sample Data", type="primary", width="stretch", key="btn_sample"):
            st.session_state.entry_mode = "sample"
            st.rerun()
    with c2:
        st.markdown('<div class="choice"><h3>Upload your own data</h3><p>A monthly CSV with at least a date and a price. '
                    'You can map columns, and add weather and disaster data for the risk tools.</p></div>', unsafe_allow_html=True)
        if st.button("Upload Your Own Data", width="stretch", key="btn_upload"):
            st.session_state.entry_mode = "upload"
            st.rerun()
    st.write("")
    mode = st.session_state.entry_mode
    if mode == "sample":
        _sample_panel()
    elif mode == "upload":
        _upload_panel()
    elif st.session_state.df is not None:
        _summary_cards(st.session_state.df)
    st.markdown("### What you will find")
    a, b, c = st.columns(3)
    a.markdown(ui.metric_card("Price forecasting", "Next month and 12 months", "Seasonal naive, regression, SARIMAX and XGBoost compared on past data"), unsafe_allow_html=True)
    b.markdown(ui.metric_card("Disaster risk", "Probability by state", "Floods, droughts, heatwaves and cyclones, estimated from weather history"), unsafe_allow_html=True)
    c.markdown(ui.metric_card("Price spikes", "Early warnings", "Which varieties may jump by your chosen percentage, and why"), unsafe_allow_html=True)
    with st.expander("How the rolling 3-year window works"):
        st.markdown(
            "- Each forecast is trained on the **latest 36 consecutive months** up to the forecast origin, and nothing later.\n"
            "- When a new month arrives, the window moves forward by one month; the oldest month drops out.\n"
            "- Older history is still charted, but never used to fit the selected model.\n"
            "- Model comparisons replay this process on past months (rolling-origin validation), never with random splits.")
