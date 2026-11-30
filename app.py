"""Seed Price Outlook: Streamlit entrypoint and navigation.

Run with:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Seed Price Outlook", page_icon=":material/agriculture:", layout="wide", initial_sidebar_state="expanded")

from src import ui  # noqa: E402  (must come after set_page_config)
from src.home import render_home  # noqa: E402

ui.inject_css()
ui.init_state()
ui.sidebar_brand()

pages = [
    st.Page(render_home, title="Home", icon=":material/home:", url_path="home", default=True),
    st.Page("pages/price_forecasting.py", title="Price Forecasting", icon=":material/trending_up:", url_path="forecasting"),
    st.Page("pages/disaster_risk.py", title="Disaster Risk", icon=":material/thunderstorm:", url_path="disaster-risk"),
    st.Page("pages/price_spike_analysis.py", title="Price Spike Analysis", icon=":material/bolt:", url_path="price-spikes"),
    st.Page("pages/model_performance.py", title="Model Performance", icon=":material/monitoring:", url_path="performance"),
]
nav = st.navigation(pages)
nav.run()
