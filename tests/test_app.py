from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["pages/price_forecasting.py", "pages/disaster_risk.py", "pages/price_spike_analysis.py", "pages/model_performance.py"]


def _app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240)
    at.run()
    assert not at.exception
    return at


def test_pages_without_data_show_empty_state():
    at = _app()
    for p in PAGES:
        at.switch_page(p).run()
        assert not at.exception, p


def test_all_pages_with_sample_data():
    at = _app()
    next(b for b in at.button if b.label == "Explore with Sample Data").click().run()
    assert at.session_state.source == "synthetic"
    for p in PAGES:
        at.switch_page(p).run()
        assert not at.exception, (p, [e.value for e in at.exception])


def test_twelve_month_mode_and_retrain_moves_window():
    at = _app()
    next(b for b in at.button if b.label == "Explore with Sample Data").click().run()
    at.switch_page(PAGES[0]).run()
    at.radio(key="fc_mode").set_value("Next 12 months").run()
    assert not at.exception
    n0, k0 = len(at.session_state.df), at.session_state.data_key
    at.number_input[0].set_value(66.0)
    next(b for b in at.button if b.label == "Add and retrain").click().run()
    assert len(at.session_state.df) == n0 + 1 and at.session_state.data_key != k0 and not at.exception
