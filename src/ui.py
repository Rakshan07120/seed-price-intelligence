"""Shared Streamlit UI helpers: theme, cards, alerts, session state, selectors."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from .data_generator import SYNTHETIC_LABEL

CSS = """
<style>
:root{--forest:#1F4D3A;--forest-dark:#143528;--moss:#4F7942;--sage:#A9C3A1;--cream:#F7F3E8;--cream-dark:#EDE7D3;
--paper:#FFFDF6;--line:#E2DAC0;--wheat:#D2A94B;--ink:#1E2A22;--muted:#66705F;--alert:#A8403A;--watch:#C58B1E;}
.stApp{background:var(--cream);color:var(--ink);}
.block-container{padding-top:4.5rem;max-width:1180px;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif !important;color:var(--forest);letter-spacing:-0.01em;font-weight:700;}
.stApp .hero h1{color:var(--cream) !important;}
[data-testid="stSidebar"]{background:var(--cream-dark);border-right:1px solid var(--line);}
.brand{display:flex;gap:.7rem;align-items:center;padding:.2rem 0 1rem 0;}
.brand svg{flex:none}
.brand b{font-family:Georgia,serif;font-size:1.12rem;color:var(--forest);line-height:1.15;display:block}
.brand span{font-size:.78rem;color:var(--muted)}
.hero{position:relative;overflow:hidden;border-radius:20px;padding:2.6rem 2.8rem 3.4rem;margin-bottom:1.4rem;color:var(--cream);
background:linear-gradient(135deg,#143528 0%,#1F4D3A 58%,#2E6B4F 100%);box-shadow:0 6px 24px rgba(20,53,40,.18);}
.hero h1{color:var(--cream);font-size:2.5rem;margin:0 0 .5rem 0;line-height:1.1;max-width:30ch}
.hero p{color:#DDE7D6;font-size:1.05rem;max-width:58ch;margin:0;line-height:1.55}
.hero .rows{position:absolute;left:-10%;right:-10%;bottom:-8px;height:48%;opacity:.55;
background:repeating-linear-gradient(90deg,rgba(210,169,75,0) 0 34px,rgba(210,169,75,.32) 34px 37px);
transform:perspective(260px) rotateX(58deg);transform-origin:bottom;
-webkit-mask-image:linear-gradient(to top,#000 20%,transparent);mask-image:linear-gradient(to top,#000 20%,transparent);}
.hero .sun{position:absolute;right:-60px;top:-70px;width:230px;height:230px;border-radius:50%;
background:radial-gradient(circle,rgba(210,169,75,.5),rgba(210,169,75,0) 68%);}
.page-head{margin:.2rem 0 1rem 0}
.page-head h1{font-size:2rem;margin:0}
.page-head p{color:var(--muted);margin:.2rem 0 0 0;max-width:70ch}
.metric{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:1rem 1.15rem;box-shadow:0 1px 2px rgba(31,77,58,.07);
transition:box-shadow .15s ease,transform .15s ease;height:100%;min-height:7.6rem}
.metric:hover{box-shadow:0 5px 14px rgba(31,77,58,.13);transform:translateY(-1px)}
.metric .l{font-size:.85rem;color:var(--muted)}
.metric .v{font-family:Georgia,serif;font-size:1.85rem;color:var(--forest);line-height:1.2;margin:.15rem 0}
.metric .s{font-size:.82rem;color:var(--muted)}
.metric.alert{border-left:5px solid var(--alert)} .metric.watch{border-left:5px solid var(--watch)} .metric.ok{border-left:5px solid var(--moss)}
.note{border-radius:12px;padding:.85rem 1.1rem;margin:.6rem 0;border:1px solid var(--line);background:var(--paper);line-height:1.5}
.note b{display:block;margin-bottom:.1rem}
.note.info{border-left:5px solid var(--moss)} .note.watch{border-left:5px solid var(--watch);background:#FFF8E6}
.note.alert{border-left:5px solid var(--alert);background:#FBEDEA} .note.ok{border-left:5px solid var(--moss)}
.badge{display:inline-block;border-radius:999px;padding:.12rem .7rem;font-size:.8rem;font-weight:600;margin-right:.35rem}
.badge.syn{background:#F6E7B8;color:#6B4E08} .badge.up{background:#D5E5D0;color:var(--forest-dark)}
.badge.forecast{background:#DCE8F2;color:#244A68} .badge.anomaly{background:#F6E7B8;color:#6B4E08} .badge.event{background:#EBD3CF;color:#6E241F}
.choice{background:var(--paper);border:1px solid var(--line);border-radius:16px;padding:1.3rem 1.4rem .8rem;min-height:11rem;margin-bottom:.6rem}
.choice h3{margin:.1rem 0 .3rem 0}
.choice p{color:var(--muted);margin:0 0 .6rem 0}
.empty{text-align:center;border:1.5px dashed var(--sage);border-radius:16px;padding:2.2rem 1.5rem;background:rgba(255,253,246,.6);color:var(--muted)}
.empty b{display:block;font-family:Georgia,serif;font-size:1.25rem;color:var(--forest);margin-bottom:.3rem}
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:600}
.stTabs [data-baseweb="tab"]{font-weight:600}
@media (max-width:700px){.hero{padding:1.6rem 1.3rem 2.6rem}.hero h1{font-size:1.7rem}}
@media (prefers-reduced-motion:reduce){.metric{transition:none}}
</style>
"""

LOGO = ('<svg width="36" height="36" viewBox="0 0 36 36" aria-hidden="true"><circle cx="18" cy="18" r="18" fill="#1F4D3A"/>'
        '<path d="M18 28V13M18 17c-3 0-5-2-5-5 3 0 5 2 5 5zM18 17c3 0 5-2 5-5-3 0-5 2-5 5zM18 23c-3 0-5-2-5-5 3 0 5 2 5 5zM18 23c3 0 5-2 5-5-3 0-5 2-5 5z" '
        'stroke="#F7F3E8" stroke-width="1.6" fill="#F7F3E8" fill-opacity=".2" stroke-linecap="round" stroke-linejoin="round"/></svg>')


def e(x) -> str:
    return html.escape(str(x))


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar_brand() -> None:
    st.sidebar.markdown(f'<div class="brand">{LOGO}<div><b>Seed Price Outlook</b><span>Forecasting and weather-risk analysis</span></div></div>',
                        unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><div class="sun"></div><h1>{e(title)}</h1><p>{e(subtitle)}</p><div class="rows"></div></div>',
                unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="page-head"><h1>{e(title)}</h1><p>{e(subtitle)}</p></div>', unsafe_allow_html=True)


def metric_card(label: str, value: str, sub: str = "", tone: str = "") -> str:
    return f'<div class="metric {tone}"><div class="l">{e(label)}</div><div class="v">{e(value)}</div><div class="s">{e(sub)}</div></div>'


def show_metrics(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        col.markdown(metric_card(*it), unsafe_allow_html=True)


def note(kind: str, title: str, body: str = "") -> None:
    st.markdown(f'<div class="note {kind}"><b>{e(title)}</b>{e(body)}</div>', unsafe_allow_html=True)


def empty_state(title: str, body: str) -> None:
    st.markdown(f'<div class="empty"><b>{e(title)}</b>{e(body)}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ session state
def init_state() -> None:
    for k, v in {"df": None, "source": None, "source_name": "", "data_key": "", "entry_mode": None, "synthetic_seed": 42,
                 "user_added": 0, "disaster_alert_pct": 30, "spike_alert_pct": 20, "spike_threshold_pct": 15}.items():
        st.session_state.setdefault(k, v)


def set_data(df: pd.DataFrame, source: str, name: str) -> None:
    from .services import data_fingerprint
    st.session_state.df = df
    st.session_state.source = source
    st.session_state.source_name = name
    st.session_state.data_key = data_fingerprint(df)
    st.session_state.user_added = 0


def update_data(df: pd.DataFrame) -> None:
    from .services import data_fingerprint
    st.session_state.df = df
    st.session_state.data_key = data_fingerprint(df)


def is_synthetic() -> bool:
    return st.session_state.get("source") == "synthetic"


def data_banner() -> None:
    src = st.session_state.get("source")
    if src == "synthetic":
        st.markdown(f'<span class="badge syn">Sample data</span> <span style="color:#6B4E08">{e(SYNTHETIC_LABEL)}. '
                    'Forecasts and risk estimates below are demonstrations only.</span>', unsafe_allow_html=True)
    elif src == "uploaded":
        extra = f" (+{st.session_state.user_added} entered here)" if st.session_state.user_added else ""
        st.markdown(f'<span class="badge up">Your data</span> <span style="color:var(--muted)">{e(st.session_state.source_name)}{e(extra)}</span>',
                    unsafe_allow_html=True)


def require_data() -> pd.DataFrame:
    df = st.session_state.get("df")
    if df is None:
        page_header("No data loaded yet")
        empty_state("Choose a dataset first", "Open the Home page and pick \"Explore with Sample Data\" or \"Upload Your Own Data\". "
                    "Then come back to this page.")
        st.stop()
    return df


def series_selector(df: pd.DataFrame, seed: bool = True) -> tuple[str, str | None]:
    """Sidebar state / seed selectors that persist across pages."""
    states = sorted(df["state"].unique())
    if st.session_state.get("sel_state") not in states:
        st.session_state["sel_state"] = states[0]
    st.sidebar.markdown("**Series**")
    state = st.sidebar.selectbox("State", states, key="sel_state")
    if not seed:
        return state, None
    seeds = sorted(df.loc[df["state"] == state, "seed_type"].unique())
    if st.session_state.get("sel_seed") not in seeds:
        st.session_state["sel_seed"] = seeds[0]
    variety = st.sidebar.selectbox("Seed variety", seeds, key="sel_seed")
    return state, variety


def fmt_price(x: float) -> str:
    return f"{x:,.2f}"
