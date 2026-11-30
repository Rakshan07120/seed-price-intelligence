import numpy as np
import pandas as pd
import pytest

from src.data_generator import generate_synthetic_data
from src.data_loader import apply_mapping, detect_columns, feature_status, read_csv_bytes, template_csv
from src.disaster_model import train_disaster_model
from src.evaluation import chronological_split, rolling_origin_validation
from src.forecasting import MODEL_NAMES, forecast_from_window, run_forecast
from src.preprocessing import InsufficientDataError, fill_gaps, build_monthly, prepare_series, training_window
from src.spike_detection import build_panel, train_spike_model


# ------------------------------------------------------------------ data generation
def test_synthetic_reproducible_and_schema(synth):
    again = generate_synthetic_data()
    pd.testing.assert_frame_equal(synth, again)
    assert not synth.equals(generate_synthetic_data(seed=7))
    assert list(synth.columns[:4]) == ["date", "state", "seed_type", "price"]
    assert synth["date"].nunique() >= 96 and synth["state"].nunique() >= 3
    assert (synth["price"] > 0).all()


def test_synthetic_not_every_disaster_spikes(synth):
    d = synth.copy()
    d["next"] = d.groupby(["state", "seed_type"]).price.pct_change().groupby([d.state, d.seed_type]).shift(-1)
    x = d[d.disaster_occurred == 1]
    share = (x["next"] >= 0.15).mean()
    assert 0.05 < share < 0.8
    assert d.drop_duplicates(["state", "date"]).disaster_occurred.sum() >= 30


# ------------------------------------------------------------------ loading / mapping
def test_template_detect_and_mapping_errors():
    raw, err = read_csv_bytes(template_csv().encode())
    assert err is None
    m = detect_columns(raw.columns)
    assert m["date"] == "date" and m["price"] == "price"
    _, rep = apply_mapping(raw, m)
    assert not rep.ok                                   # only 6 rows: helpful error, no crash
    _, rep2 = apply_mapping(raw, {"date": None, "price": None})
    assert any("Required" in e for e in rep2.errors)


def test_validation_reports_bad_rows_without_inventing_values(synth):
    raw = synth[synth.state == "Punjab"][["date", "state", "seed_type", "price", "rainfall"]].head(60).astype(object).copy()
    raw.loc[raw.index[0], "date"] = "not a date"
    raw.loc[raw.index[1], "price"] = "abc"
    raw.loc[raw.index[2], "price"] = -5
    raw.loc[raw.index[3], "rainfall"] = -10
    dup = raw.iloc[[10]].copy()
    raw = pd.concat([raw, dup], ignore_index=True)
    clean, rep = apply_mapping(raw, detect_columns(raw.columns))
    assert rep.ok and len(rep.dropped) == 3
    assert len(clean) == 58                              # 61 - 3 dropped; duplicate kept & reported
    assert any("share the same" in w for w in rep.warnings)
    assert clean["rainfall"].isna().sum() >= 1           # negative rainfall -> NaN, not a plausible number
    assert (clean["price"] > 0).all()


def test_price_only_csv_disables_dependent_features(synth):
    raw = synth[(synth.state == "Punjab") & (synth.seed_type == "Wheat")][["date", "price"]]
    clean, rep = apply_mapping(raw, detect_columns(raw.columns))
    assert rep.ok and (clean.state == "All").all()
    status = {r["feature"]: r["enabled"] for r in feature_status(clean)}
    assert status["Price forecasting"] and not status["Disaster-risk model"] and not status["Disaster timeline"]
    assert train_disaster_model(clean).status == "no_flag"


def test_disaster_flags_without_weather_is_not_modelled(synth):
    d = synth.drop(columns=["rainfall", "temperature"])
    assert train_disaster_model(d).status == "no_weather"


# ------------------------------------------------------------------ rolling window / leakage
def test_window_never_exceeds_36_and_ends_at_origin(synth):
    _, hist, _ = prepare_series(synth, "Punjab", "Wheat")
    w = training_window(hist)
    assert len(w) == 36 and w.index[-1] == hist.index[-1] and w.index[0] == hist.index[-36]
    origin = hist.index[70]
    w2 = training_window(hist, origin=origin)
    assert len(w2) == 36 and w2.index.max() == origin


def test_forecast_ignores_future_values(synth):
    _, hist, _ = prepare_series(synth, "Punjab", "Wheat")
    origin = hist.index[80]
    mutated = hist.copy()
    mutated.loc[mutated.index > origin, "price"] *= 5
    for m in MODEL_NAMES:
        a = run_forecast(hist, m, 6, origin=origin)
        b = run_forecast(mutated, m, 6, origin=origin)
        np.testing.assert_allclose(a.mean, b.mean, err_msg=m)
        assert a.n_train <= 36 and a.dates[0] > a.train_end


def test_validation_is_chronological_and_leak_free(synth):
    _, hist, _ = prepare_series(synth, "Tamil Nadu", "Paddy")
    for H in (1, 12):
        v = rolling_origin_validation(hist, MODEL_NAMES, H, n_origins=4)
        p = v.predictions
        assert v.available and (p.train_end < p.target_date).all() and (p.n_train <= 36).all()
        assert (p.target_date - p.origin).dt.days.min() > 0
        assert set(p.model) == set(MODEL_NAMES)


def test_chronological_split_purges_label_window():
    dates = pd.Series(pd.date_range("2016-01-01", periods=100, freq="MS"))
    tr, te, cutoff = chronological_split(dates, 0.25, label_horizon=3)
    assert dates[tr].max() < cutoff - pd.DateOffset(months=2) and dates[te].min() >= cutoff
    assert not (tr & te).any()


def test_spike_features_use_only_past_information(synth):
    sub = synth[(synth.state == "Punjab") & (synth.seed_type == "Wheat")].copy()
    base = build_panel(sub, 0.15).set_index("date")
    t = base.index[60]
    mutated = sub.copy()
    mutated.loc[mutated.date > t, ["price", "rainfall", "temperature", "seed_availability", "market_demand", "seed_production", "disaster_occurred"]] *= 3
    alt = build_panel(mutated, 0.15).set_index("date")
    feats = [c for c in base.columns if not c.startswith("_") and c not in ("state", "seed_type")]
    pd.testing.assert_series_equal(base.loc[t, feats], alt.loc[t, feats], check_names=False)


# ------------------------------------------------------------------ missing data / insufficient history
def test_gap_handling_and_short_history(synth):
    sub = synth[(synth.state == "Punjab") & (synth.seed_type == "Wheat")]
    # 2-month gap is interpolated and flagged; 4-month gap breaks eligibility
    gap2 = sub[~sub.date.isin(pd.to_datetime(["2023-03-01", "2023-04-01"]))]
    _, hist, info = prepare_series(gap2, "Punjab", "Wheat")
    assert info.n_imputed == 2 and info.n_eligible == 120
    gap4 = sub[~sub.date.isin(pd.date_range("2024-01-01", periods=4, freq="MS"))]
    _, hist4, info4 = prepare_series(gap4, "Punjab", "Wheat")
    assert info4.n_unfilled == 4 and hist4.index[0] == pd.Timestamp("2024-05-01")
    short = sub.head(20)
    _, h, _ = prepare_series(short, "Punjab", "Wheat")
    with pytest.raises(InsufficientDataError):
        run_forecast(h, "SARIMAX", 1)
    v = rolling_origin_validation(h, MODEL_NAMES, 1)
    assert not v.available and v.message and v.summary.empty        # no fabricated metrics


def test_duplicate_months_are_averaged(synth):
    sub = synth[(synth.state == "Punjab") & (synth.seed_type == "Wheat")]
    dup = pd.concat([sub, sub.iloc[[5]].assign(price=sub.iloc[5].price + 10)])
    m, n = build_monthly(dup, "Punjab", "Wheat")
    assert n == 1 and m.loc[sub.iloc[5].date, "price"] == pytest.approx(sub.iloc[5].price + 5)


def test_models_handle_36_and_24_months(synth):
    _, hist, _ = prepare_series(synth, "Maharashtra", "Maize")
    for n in (36, 24):
        win = hist.tail(n)
        for m in MODEL_NAMES:
            fc = forecast_from_window(m, win, 12)
            assert len(fc.mean) == 12 and np.isfinite(fc.mean).all() and fc.n_train == n


def test_classifiers_report_status_not_fake_metrics(synth):
    tiny = synth[synth.state == "Punjab"]
    tiny = tiny[tiny.date < "2018-01-01"]
    s = train_spike_model(tiny, 0.15)
    assert s.status == "insufficient" and s.metrics == {}
    ok = train_spike_model(synth, 0.15)
    assert ok.status == "ok" and ok.metrics["pr_auc"] > ok.metrics["prevalence"]
    d = train_disaster_model(synth, 3)
    assert d.status == "ok" and 0 <= d.current.probability.max() <= 1


def test_detection_handles_verbose_headers():
    m = detect_columns(["Month", "Seed Price (Rs/kg)", "Rain (mm)", "Region", "Crop"])
    assert m["price"] == "Seed Price (Rs/kg)" and m["seed_type"] == "Crop" and m["state"] == "Region" and m["rainfall"] == "Rain (mm)"
