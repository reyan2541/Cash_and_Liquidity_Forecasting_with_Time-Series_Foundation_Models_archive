"""ATM Cash Planner: interactive front end for Project 10.

Run locally from the project root:
    streamlit run app/streamlit_app.py

Design notes
- Chart method follows a data-viz procedure: form first, colour by job, a validated
  categorical palette (fixed order, colour follows the model everywhere), thin marks,
  hover on every chart, legend + table view for every multi-series chart.
- Layout patterns from international dashboards: headline titles that state the
  takeaway (FT / The Economist), Chart | Table | Source tabs (Our World in Data),
  KPI strip with filters above the charts (Stripe, Linear).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, data, metrics  # noqa: E402

TABLES = ROOT / "results" / "tables"
FORECASTS = ROOT / "results" / "forecasts"
RESULTS = ROOT / "results"
REPO = "https://github.com/reyan2541/Cash_and_Liquidity_Forecasting_with_Time-Series_Foundation_Models"

# --------------------------------------------------------------------------- #
# Design tokens
# --------------------------------------------------------------------------- #
# Validated categorical palette (8 slots, fixed order; all hard checks pass in light mode;
# four slots are < 3:1 on white, so every chart ships direct labels or a table view).
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, SURFACE, SOFT = "#191919", "#666666", "#ececec", "#ffffff", "#f6f7f9"
GOOD, WARN, CRIT = "#0aac23", "#fbb315", "#dc3c3d"
NAVY = "#14213d"

# Colour follows the model (entity) on every chart, never its rank.
# The eight models that carry the story get the eight slots; context models are grey + dashed.
MODELS = {
    #  key                      label                       family             colour     dash
    "lightgbm":              ("LightGBM (tuned)",          "Baseline",        SLOT[0], None),
    "chronos2_zs_cov":       ("Chronos-2 ZS + calendar",   "Zero-shot TSFM",  SLOT[1], None),
    "chronos_bolt_small_ft": ("Chronos-Bolt-Small FT",     "Fine-tuned TSFM", SLOT[2], None),
    "ets":                   ("AutoETS",                   "Baseline",        SLOT[3], None),
    "chronos2_ft_lora":      ("Chronos-2 FT (LoRA)",       "Fine-tuned TSFM", SLOT[4], None),
    "chronos_bolt_base_zs":  ("Chronos-Bolt-Base ZS",      "Zero-shot TSFM",  SLOT[5], None),
    "chronos2_ft":           ("Chronos-2 FT",              "Fine-tuned TSFM", SLOT[6], None),
    "chronos2_zs":           ("Chronos-2 ZS",              "Zero-shot TSFM",  SLOT[7], None),
    "arima":                 ("AutoARIMA",                 "Baseline",        "#8c8c8c", "dash"),
    "seasonal_naive":        ("Seasonal naive",            "Baseline",        "#b8b8b8", "dot"),
    "chronos_bolt_small_zs": ("Chronos-Bolt-Small ZS",     "Zero-shot TSFM",  "#7a7a7a", "dashdot"),
    "chronos2_ft_cov":       ("Chronos-2 FT + calendar",   "Fine-tuned TSFM", "#4d4d4d", "longdash"),
}
LABEL = {k: v[0] for k, v in MODELS.items()}
COLOR = {k: v[2] for k, v in MODELS.items()}
DASH = {k: v[3] for k, v in MODELS.items()}
KEY_BY_LABEL = {v[0]: k for k, v in MODELS.items()}
QUANTILES = np.array(config.QUANTILES)
PLOT_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}

st.set_page_config(page_title="ATM Cash Planner · Time-Series Foundation Models", page_icon="🏧",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown(f"""
<style>
  .block-container {{padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1360px;}}
  h1 {{font-size: 2.0rem !important; letter-spacing: -0.02em; color: {TEXT};}}
  h2, h3 {{letter-spacing: -0.01em; color: {TEXT};}}
  .eyebrow {{font-size: .74rem; letter-spacing: .14em; text-transform: uppercase; color: {SLOT[0]};
             font-weight: 700; margin-bottom: 2px;}}
  .lede {{color: {TEXT2}; font-size: 1.02rem; max-width: 980px; margin-top: -6px;}}
  .hero {{background: {NAVY}; border-radius: 16px; padding: 30px 34px; color: #fff; margin-bottom: 16px;
          background-image: radial-gradient(circle at 88% 20%, rgba(37,125,224,.55), transparent 42%),
                            radial-gradient(circle at 70% 120%, rgba(244,114,48,.35), transparent 40%);}}
  .hero .eyebrow {{color: #9cc3f5;}}
  .hero h1 {{color: #fff !important; font-size: 2.25rem !important; margin: 6px 0 10px 0; line-height: 1.12;}}
  .hero p {{color: #dbe4f3; font-size: 1.03rem; margin: 0; max-width: 920px;}}
  .hero .who {{color: #9fb0cc; font-size: .84rem; margin-top: 14px;}}
  .kpi {{background: {SURFACE}; border: 1px solid #e6e8ec; border-radius: 12px; padding: 14px 16px; height: 100%;}}
  .kpi .l {{font-size: .78rem; color: {TEXT2}; text-transform: uppercase; letter-spacing: .06em;}}
  .kpi .v {{font-size: 1.65rem; font-weight: 700; color: {TEXT}; line-height: 1.15; margin-top: 4px;
            font-variant-numeric: tabular-nums;}}
  .kpi .s {{font-size: .8rem; color: {TEXT2}; margin-top: 4px;}}
  .card {{background: {SOFT}; border: 1px solid #eceef2; border-radius: 12px; padding: 16px 18px; height: 100%;}}
  .card h4 {{margin: 0 0 6px 0; color: {TEXT}; font-size: 1.0rem;}}
  .card p {{color: #333; font-size: .92rem; margin: 0 0 6px 0;}}
  .chip {{display: inline-block; border: 1px solid #d9dde3; border-radius: 999px; padding: 2px 10px;
          font-size: .76rem; color: {TEXT2}; margin: 0 6px 6px 0; background: #fff;}}
  .status {{display: inline-block; border-radius: 6px; padding: 1px 8px; font-size: .78rem; font-weight: 600;}}
  .good {{background: #e6f7e9; color: #0b6b1c;}} .crit {{background: #fdeaea; color: #a32223;}}
  .warn {{background: #fff5dc; color: #7a5300;}}
  .chart-title {{font-size: 1.12rem; font-weight: 700; color: {TEXT}; margin: 6px 0 0 0;}}
  .chart-sub {{font-size: .86rem; color: {TEXT2}; margin: 2px 0 4px 0;}}
  .source {{font-size: .76rem; color: #8a8a8a; margin-top: -6px;}}
  .look {{border-left: 3px solid {SLOT[0]}; padding: 8px 14px; background: {SOFT}; border-radius: 0 10px 10px 0;
          color: #333; font-size: .93rem; margin: 6px 0 12px 0;}}
  div[data-testid="stSidebar"] {{background: #fafbfc; border-right: 1px solid #eceef2;}}
  .foot {{color: #8a8a8a; font-size: .78rem; margin-top: 30px; border-top: 1px solid #eceef2; padding-top: 10px;}}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Data (cached)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_data():
    y, mask, dates, ids = data.load()
    return y, mask, dates, list(ids)


@st.cache_data(show_spinner=False)
def load_forecasts():
    out = {}
    for m in MODELS:
        p = FORECASTS / f"{m}.npz"
        if p.exists():
            out[m] = np.load(p, allow_pickle=False)["q"].astype(np.float64)   # [origin, series, H, 9]
    return out


@st.cache_data(show_spinner=False)
def table(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(TABLES / name, **kw)


@st.cache_data(show_spinner=False)
def per_horizon_error():
    y, _, _, _ = load_data()
    fc = load_forecasts()
    H = config.HORIZON
    res = {}
    for m, q in fc.items():
        errs = []
        for o, c in enumerate(config.TEST_CUTOFFS):
            errs.append(metrics.scaled_abs_errors(y[:, c:c + H], q[o, :, :, 4], metrics.mase_scale(y[:, :c])))
        res[m] = np.nanmean(np.stack(errs), axis=(0, 1))
    return res


def atm_window_mase(m: str, i: int, o: int) -> float:
    c = config.TEST_CUTOFFS[o]
    scale = metrics.mase_scale(y[i:i + 1, :c])
    e = metrics.scaled_abs_errors(y[i:i + 1, c:c + config.HORIZON], FC[m][o, i:i + 1, :, 4], scale)
    return float(np.nanmean(e))


def quantile_at(q: np.ndarray, tau: float) -> np.ndarray:
    tau = float(np.clip(tau, QUANTILES[0], QUANTILES[-1]))
    j = int(np.searchsorted(QUANTILES, tau))
    if j < len(QUANTILES) and np.isclose(QUANTILES[j], tau):
        return q[..., j]
    lo, hi = j - 1, j
    w = (tau - QUANTILES[lo]) / (QUANTILES[hi] - QUANTILES[lo])
    return (1 - w) * q[..., lo] + w * q[..., hi]


# --------------------------------------------------------------------------- #
# Presentation helpers
# --------------------------------------------------------------------------- #
def style(fig: go.Figure, height=400, ytitle="", xtitle="", legend=True, hover="x unified"):
    fig.update_layout(
        height=height, template="plotly_white", hovermode=hover, barcornerradius=4,
        margin=dict(l=8, r=8, t=36 if legend else 12, b=8),
        font=dict(family="Inter, 'Segoe UI', system-ui, sans-serif", size=13, color=TEXT),
        yaxis_title=ytitle, xaxis_title=xtitle, showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=12)),
        hoverlabel=dict(bgcolor="white", font_size=12, bordercolor="#d9dde3"),
        bargap=0.25, bargroupgap=0.08,
    )
    fig.update_xaxes(showgrid=False, linecolor="#cfd4da", tickfont=dict(color=TEXT2), title_font=dict(color=TEXT2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=TEXT2), title_font=dict(color=TEXT2))
    return fig


def line(m: str, x, yv, name=None, width=2.0, **kw):
    return go.Scatter(x=x, y=yv, name=name or LABEL[m], mode="lines",
                      line=dict(color=COLOR[m], width=width, dash=DASH[m]), **kw)


def chart_block(title: str, subtitle: str, fig: go.Figure, df: pd.DataFrame | None = None,
                source: str = "", key: str = "", fmt: dict | None = None):
    """Headline title + Chart | Table tabs + source line (OWID pattern)."""
    st.markdown(f'<div class="chart-title">{title}</div><div class="chart-sub">{subtitle}</div>',
                unsafe_allow_html=True)
    if df is None:
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG, key=f"c_{key}")
    else:
        t1, t2 = st.tabs(["📈 Chart", "🔢 Table"])
        with t1:
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG, key=f"c_{key}")
        with t2:
            st.dataframe(df.style.format(fmt or {}, precision=3), width="stretch", hide_index=True)
    if source:
        st.markdown(f'<div class="source">Source: {source}</div>', unsafe_allow_html=True)


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def card(col, title, body):
    col.markdown(f'<div class="card"><h4>{title}</h4>{body}</div>', unsafe_allow_html=True)


def header(eyebrow, title, lede):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="lede">{lede}</p>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Globals
# --------------------------------------------------------------------------- #
y, mask, dates, ids = load_data()
FC = load_forecasts()
MAIN = table("main_results.csv")
M = MAIN.set_index("model")
WINDOWS = {o: f"Window {o + 1} · {dates[c].strftime('%d %b %Y')} – {dates[c + config.HORIZON - 1].strftime('%d %b %Y')}"
           for o, c in enumerate(config.TEST_CUTOFFS)}
WINDOW_NOTE = {0: "includes Christmas & New Year", 1: "ordinary winter weeks", 2: "includes Easter & May bank holiday"}
TRAITS = table("atm_traits.csv", index_col=0)
SRC_MAIN = "stored test-set forecasts, results/forecasts/*.npz (3 windows × 111 ATMs × 56 days)"


# --------------------------------------------------------------------------- #
# The cash-planning view (used by the planner and by every case study)
# --------------------------------------------------------------------------- #
def render_plan(atm: str, origin: int, ratio: float, days: int, models: list[str], key: str,
                band: str | None = None):
    tau = ratio / (1 + ratio)
    i = ids.index(atm)
    c = config.TEST_CUTOFFS[origin]
    hist = 35
    t_hist, t_fut = dates[c - hist:c], dates[c:c + days]
    actual = y[i, c:c + days]
    obs = ~np.isnan(actual)

    rows, loads = [], {}
    for m in models:
        load = quantile_at(FC[m][origin, i, :days], tau)
        loads[m] = load
        nv = metrics.newsvendor(actual, load, cu=ratio, co=1.0)
        rows.append({"Model": LABEL[m], "Cost per unit demand": nv["cost_rel"],
                     "Stock-out days": int(np.sum(actual[obs] > load[obs])),
                     "Unmet demand %": 100 * nv["unmet_share"], "Idle cash %": 100 * nv["idle_cash_ratio"],
                     "Cash loaded": float(np.nansum(load[obs]))})
    sc = pd.DataFrame(rows).sort_values("Cost per unit demand").reset_index(drop=True)
    best, worst = sc.iloc[0], sc.iloc[-1]

    k = st.columns(4)
    kpi(k[0], "Cheapest plan", best["Model"], f"cost {best['Cost per unit demand']:.3f} per unit of demand")
    kpi(k[1], "Customers withdrew", f"{np.nansum(actual):,.0f}", f"over {int(obs.sum())} observed days")
    kpi(k[2], "Service target", f"{tau:.0%}", f"a stock-out costs {ratio:g}× idle cash")
    kpi(k[3], "Stock-out days", f"{sc['Stock-out days'].min()} – {sc['Stock-out days'].max()}",
        f"fewest to most across plans, of {int(obs.sum())} days")

    band = band or models[0]
    fig = go.Figure()
    qb = FC[band][origin, i, :days]
    fig.add_trace(go.Scatter(x=list(t_fut) + list(t_fut[::-1]), y=list(qb[:, 8]) + list(qb[::-1, 0]),
                             fill="toself", fillcolor="rgba(37,125,224,0.10)", line=dict(width=0),
                             name=f"80% interval · {LABEL[band]}", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t_hist, y=y[i, c - hist:c], name="history", mode="lines",
                             line=dict(color="#b8b8b8", width=1.5)))
    for m in models:
        fig.add_trace(line(m, t_fut, loads[m], name=f"{LABEL[m]} load"))
    fig.add_trace(go.Scatter(x=t_fut, y=actual, name="actual withdrawals", mode="lines+markers",
                             line=dict(color=TEXT, width=2), marker=dict(size=8, line=dict(color="white", width=2))))
    short = obs & np.any(np.stack([actual > loads[m] for m in models]), axis=0)
    if short.any():
        fig.add_trace(go.Scatter(x=t_fut[short], y=actual[short], name="a plan ran short", mode="markers",
                                 marker=dict(symbol="x", size=11, color=CRIT, line=dict(width=2.5, color=CRIT))))
    fig.add_vline(x=t_fut[0], line_dash="dot", line_color="#9aa0a6")
    fig.add_annotation(x=t_fut[0], y=1, yref="paper", text="plan made here", showarrow=False,
                       xanchor="left", font=dict(size=11, color=TEXT2))
    plan = pd.DataFrame({"Date": t_fut.strftime("%a %d %b %Y")})
    for m in models:
        plan[LABEL[m]] = np.round(loads[m], 1)
    plan["Actual"] = np.round(actual, 1)
    chart_block(f"Cash to load at {atm} vs what customers withdrew",
                f"{WINDOWS[origin]} ({WINDOW_NOTE[origin]}). Each line is a model's loading plan: its "
                f"{tau:.2f}-quantile forecast. ✕ marks days where at least one plan ran out.",
                style(fig, 440, "cash (NN5 units)"), plan, SRC_MAIN, key=f"{key}_plan",
                fmt={c: "{:.1f}" for c in plan.columns if c != "Date"})

    def flag(r):
        s = '<span class="status good">✓ cheapest</span>' if r.name == 0 else (
            '<span class="status crit">✕ most expensive</span>' if r.name == len(sc) - 1 else "")
        return s
    st.markdown('<div class="chart-title">Scorecard</div><div class="chart-sub">Newsvendor cost = (stock-out '
                f'penalty × unmet demand + idle cash) ÷ demand, with penalty {ratio:g}. Lower is better.</div>',
                unsafe_allow_html=True)
    st.dataframe(sc.style.format({"Cost per unit demand": "{:.3f}", "Unmet demand %": "{:.1f}",
                                  "Idle cash %": "{:.1f}", "Cash loaded": "{:,.0f}"})
                 .bar(subset=["Cost per unit demand"], color="#cfe0f7", vmin=0),
                 width="stretch", hide_index=True, key=f"{key}_score")
    st.download_button("⬇ Download loading plan (CSV)", plan.to_csv(index=False).encode(),
                       f"loading_plan_{atm}_{dates[c].date()}.csv", "text/csv", key=f"{key}_dl")
    return sc


# --------------------------------------------------------------------------- #
# Live Chronos helpers
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading Chronos-Bolt-Small (first run only, ~20 s)…")
def get_pipeline():
    import torch
    from chronos import BaseChronosPipeline
    torch.set_num_threads(2)
    return BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu",
                                               torch_dtype=torch.float32)


def live_forecast(series: np.ndarray, horizon: int) -> np.ndarray:
    import torch
    pipe = get_pipeline()
    ctx = torch.tensor(np.asarray(series, dtype=np.float32)[-512:])
    qs, _ = pipe.predict_quantiles(ctx[None], prediction_length=horizon, quantile_levels=list(config.QUANTILES))
    return qs[0].numpy()


def chronos_available() -> tuple[bool, str]:
    try:
        get_pipeline()
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, str(e)


def live_compare(atm: str, cut: int, horizon: int, ratio: float, variant: str, key: str):
    """Clean history vs a damaged / shortened history, both forecast live by Chronos-Bolt."""
    ok, err = chronos_available()
    if not ok:
        st.error(f"Chronos could not be loaded here ({err}). All other pages use stored forecasts.")
        return
    i = ids.index(atm)
    tau = ratio / (1 + ratio)
    clean = y[i, :cut].copy()
    if variant == "outage":
        alt = clean.copy()
        alt[-14:] = np.nan
        alt_name = "last 14 days missing (feed outage)"
    else:
        alt = clean[-28:].copy()
        alt_name = "only 28 days of history (new ATM)"
    t0 = time.time()
    q_clean, q_alt = live_forecast(clean, horizon), live_forecast(alt, horizon)
    secs = time.time() - t0
    fut = dates[cut:cut + horizon]
    actual = y[i, cut:cut + horizon]
    l_clean, l_alt = quantile_at(q_clean, tau), quantile_at(q_alt, tau)
    nv_c = metrics.newsvendor(actual, l_clean, cu=ratio, co=1.0)
    nv_a = metrics.newsvendor(actual, l_alt, cu=ratio, co=1.0)
    k = st.columns(4)
    kpi(k[0], "Cost · full history", f"{nv_c['cost_rel']:.3f}", "per unit of demand")
    kpi(k[1], "Cost · " + ("14-day outage" if variant == "outage" else "28-day history"), f"{nv_a['cost_rel']:.3f}",
        f"{100 * (nv_a['cost_rel'] / nv_c['cost_rel'] - 1):+.1f}% vs full history")
    kpi(k[2], "Stock-out days", f"{int(np.nansum(actual > l_clean))} → {int(np.nansum(actual > l_alt))}",
        "full history → " + ("outage" if variant == "outage" else "28-day history"))
    kpi(k[3], "Two live forecasts", f"{secs:.1f} s", "Chronos-Bolt-Small on CPU")
    fig = go.Figure()
    shown = 63
    hist_x = dates[cut - shown:cut]
    hv = y[i, cut - shown:cut].copy()
    fig.add_trace(go.Scatter(x=hist_x, y=hv, name="history", line=dict(color="#b8b8b8", width=1.5)))
    if variant == "outage":
        fig.add_vrect(x0=dates[cut - 14], x1=dates[cut - 1], fillcolor="rgba(220,60,61,0.08)", line_width=0,
                      annotation_text="hidden from model", annotation_position="top left",
                      annotation_font=dict(size=11, color=CRIT))
    else:
        fig.add_vrect(x0=dates[cut - 28], x1=dates[cut - 1], fillcolor="rgba(37,125,224,0.08)", line_width=0,
                      annotation_text="all the model sees", annotation_position="top left",
                      annotation_font=dict(size=11, color=SLOT[0]))
    fig.add_trace(go.Scatter(x=fut, y=l_clean, name="load · full history", line=dict(color=SLOT[0], width=2)))
    fig.add_trace(go.Scatter(x=fut, y=l_alt, name=f"load · {alt_name}", line=dict(color=SLOT[1], width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=fut, y=actual, name="actual withdrawals", mode="lines+markers",
                             line=dict(color=TEXT, width=2), marker=dict(size=8, line=dict(color="white", width=2))))
    df = pd.DataFrame({"Date": fut.strftime("%a %d %b %Y"), "Load · full history": l_clean,
                       f"Load · {variant}": l_alt, "Actual": actual})
    chart_block(f"{atm}: how much does a {'feed outage' if variant == 'outage' else 'short history'} hurt?",
                f"Chronos-Bolt-Small zero-shot, loading the {tau:.2f} quantile from {dates[cut].strftime('%d %b %Y')}.",
                style(fig, 420, "cash (NN5 units)"), df, "live inference on NN5 history", key=key,
                fmt={c: "{:.1f}" for c in df.columns if c != "Date"})


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
PAGES = ["🏠 Overview", "🎬 Case studies", "🧮 Cash planner", "🏆 Leaderboard", "🔧 Fine-tuning",
         "🛡️ Responsible AI", "⚡ Live lab", "ℹ️ About"]
with st.sidebar:
    st.markdown("## 🏧 ATM Cash Planner")
    st.caption("Time-series foundation models for cash & liquidity forecasting")
    page = st.radio("Navigate", PAGES, label_visibility="collapsed", key="nav")
    st.divider()
    st.markdown(f"[📄 Report (4 pages)]({REPO}/blob/main/report/report.pdf)  \n"
                f"[📘 Technical documentation]({REPO}/blob/main/report/technical_documentation.pdf)  \n"
                f"[🎤 Slides]({REPO}/blob/main/report/slides.pdf)  \n"
                f"[💻 GitHub repository]({REPO})")
    st.divider()
    st.caption("**Anwar Gashaw** · ID GSR/8817/18  \nAI in Financial Services · Project 10  \n"
               "MSc in AI · Addis Ababa University  \nInstructor: Natnael Argaw (PhD)")

page = page.split(" ", 1)[1]

# =========================================================================== #
# Overview
# =========================================================================== #
if page == "Overview":
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">AI in Financial Services · Project 10 · The Payments job</div>
      <h1>Is zero-shot good enough?<br>Forecasting ATM cash with time-series foundation models</h1>
      <p>Every day a bank decides how much cash to load into each ATM. Too little and customers are turned away;
      too much and money sits idle. This dashboard compares Amazon's Chronos foundation models, zero-shot and
      fine-tuned, against ARIMA, ETS and a tuned LightGBM on 111 UK ATMs, and prices every forecast as a
      cash-loading decision.</p>
      <div class="who">Anwar Gashaw · GSR/8817/18 · MSc in AI, Addis Ababa University · Instructor: Natnael Argaw (PhD)</div>
    </div>""", unsafe_allow_html=True)
    k = st.columns(5)
    kpi(k[0], "ATMs · days", "111 · 791", "NN5, UK, 1996–1998")
    kpi(k[1], "Models compared", "12", "classical · GBM · zero-shot · fine-tuned")
    kpi(k[2], "Best 8-week error", f"{M.loc['lightgbm', 'MASE']:.3f}", "MASE · tuned LightGBM")
    kpi(k[3], "Best week-1 error", f"{M.loc['chronos2_ft_cov', 'MASE_h1-7']:.3f}", "MASE · Chronos-2 + calendar")
    kpi(k[4], "Zero-shot vs ARIMA", f"−{100 * (1 - M.loc['chronos2_zs_cov', 'MASE'] / M.loc['arima', 'MASE']):.0f}%",
        "error, Chronos-2 with no training")
    st.write("")
    a, b = st.columns(2)
    card(a, "Q1 · Is zero-shot good enough?",
         "<p>✅ <b>Yes, to replace classical models and for the first week.</b> Zero-shot Chronos-2 with calendar "
         f"covariates beats AutoARIMA by 19% without training and in week 1 is within 0.004 of the best model "
         f"({M.loc['chronos2_zs_cov', 'MASE_h1-7']:.3f} vs {M.loc['lightgbm', 'MASE_h1-7']:.3f} for LightGBM).</p>"
         "<p>❌ <b>No, for 8-week planning.</b> A tuned global LightGBM with calendar features has the lowest error "
         "and stock-out cost, and is better on 84% of ATMs (significant).</p>")
    card(b, "Q2 · When does fine-tuning pay off?",
         f"<p>✅ <b>When the base model lacks domain skill.</b> Chronos-Bolt improves on 89% of ATMs "
         f"({M.loc['chronos_bolt_small_zs', 'MASE']:.3f} → {M.loc['chronos_bolt_small_ft', 'MASE']:.3f}).</p>"
         "<p>❌ <b>Not for a strong model validated without holidays.</b> Chronos-2 gets better on normal days but "
         "worse at Christmas (2.45 vs 2.05). LoRA (1% of weights, 4 min) shows the same pattern, milder.</p>")
    st.write("")
    ph = per_horizon_error()
    keys = ["lightgbm", "chronos2_zs_cov", "chronos2_ft", "ets"]
    fig = go.Figure()
    for m in keys:
        s = pd.Series(ph[m]).rolling(7, center=True, min_periods=1).mean()
        fig.add_trace(line(m, np.arange(1, config.HORIZON + 1), s, width=2.4 if m in keys[:2] else 2))
    fig.add_vrect(x0=1, x1=7, fillcolor="rgba(244,114,48,0.07)", line_width=0, annotation_text="week 1",
                  annotation_position="top left", annotation_font=dict(size=11, color=TEXT2))
    df = pd.DataFrame({"Day ahead": np.arange(1, config.HORIZON + 1)} | {LABEL[m]: ph[m] for m in keys})
    chart_block("Foundation models lead the first week; LightGBM leads from week two",
                "Mean scaled error of the median forecast by day ahead (7-day rolling mean). The bump around day 21 "
                "is Christmas in window 1.", style(fig, 380, "scaled absolute error", "days ahead"), df, SRC_MAIN,
                key="ov_h")
    st.markdown('<div class="chart-title">How the study was built: the course\'s five steps</div>', unsafe_allow_html=True)
    s = st.columns(5)
    for col, (t, d) in zip(s, [
        ("1 · Precedent", "Banks forecast per-ATM withdrawals to schedule cash-in-transit; NN5 was built on this. C1–C6 mapped."),
        ("2 · Leakage-free baseline", "Rolling origins, no random splits, models frozen before the test, censored days never scored."),
        ("3 · State of the art", "Chronos-Bolt (never saw NN5) and Chronos-2: zero-shot, covariates, full and LoRA fine-tuning."),
        ("4 · Evaluation", "MASE, sMAPE, quantile loss, stock-out cost; ablations, bootstrap tests, error analysis."),
        ("5 · Responsible AI", "Calibration, service parity, robustness to data faults, model card, failure modes.")]):
        card(col, t, f"<p>{d}</p>")
    st.info("🎬 New here? Open **Case studies** in the sidebar for one-click scenarios you can show in a demo.")


# =========================================================================== #
# Case studies
# =========================================================================== #
elif page == "Case studies":
    header("Guided scenarios", "Case studies",
           "One click per scenario. Each case loads an ATM, a planning window and the models that tell the story, "
           "with what to look for. Every chart has a Chart | Table switch and every plan can be downloaded.")
    g_bolt = np.load(RESULTS / "ft_gain_chronos_bolt_small_ft.npy")
    g_c2 = np.load(RESULTS / "ft_gain_chronos2_ft.npy")
    atm_bolt_best = ids[int(np.argmax(g_bolt))]
    atm_c2_worst = ids[int(np.argmin(g_c2))]
    atm_low, atm_high = TRAITS.volume.idxmin(), TRAITS.volume.idxmax()
    atm_hard = table("worst_atms.csv").atm.iloc[0]

    CASES = {
        "1 · An ordinary week": "ordinary",
        "2 · The Christmas rush": "christmas",
        "3 · Easter and the May bank holiday": "easter",
        "4 · Where fine-tuning helped most": "ft_help",
        "5 · Where fine-tuning hurt most": "ft_hurt",
        "6 · Small vs large ATM (service parity)": "parity",
        "7 · How expensive is a stock-out? (penalty sweep)": "sweep",
        "8 · The hardest ATM to forecast": "hard",
        "9 · Data-feed outage (live)": "outage",
        "10 · Brand-new ATM, 28 days of history (live)": "cold",
    }
    choice = st.selectbox("Choose a case", list(CASES), key="case")
    case = CASES[choice]
    std = ["ets", "lightgbm", "chronos2_zs_cov", "chronos2_ft"]

    if case == "ordinary":
        st.markdown('<div class="look"><b>What to look for:</b> in an ordinary week every model loads safely: no '
                    'stock-outs and similar costs. This is why zero-shot looks "good enough" on normal days.</div>',
                    unsafe_allow_html=True)
        render_plan("NN5-042", 1, 9.0, 7, std, key="cs1")
    elif case == "christmas":
        st.markdown('<div class="look"><b>What to look for:</b> demand roughly doubles in the week before Christmas '
                    'and no model sees it coming (✕ markers). Christmas is where the money is lost, and where '
                    'fine-tuned Chronos-2 loses its edge.</div>', unsafe_allow_html=True)
        render_plan("NN5-042", 0, 9.0, 28, std, key="cs2")
    elif case == "easter":
        st.markdown('<div class="look"><b>What to look for:</b> bank holidays (Easter, 10–13 Apr 1998; May Day, '
                    '4 May) shift withdrawals to the days around them. Models with calendar knowledge '
                    '(LightGBM, Chronos-2 + calendar) handle them better.</div>', unsafe_allow_html=True)
        render_plan("NN5-042", 2, 9.0, 56, std, key="cs3")
    elif case == "ft_help":
        o = int(np.argmax([atm_window_mase("chronos_bolt_small_zs", ids.index(atm_bolt_best), w)
                           - atm_window_mase("chronos_bolt_small_ft", ids.index(atm_bolt_best), w) for w in range(3)]))
        st.markdown(f'<div class="look"><b>What to look for:</b> {atm_bolt_best} gains most from fine-tuning '
                    f'Chronos-Bolt (MASE −{g_bolt.max():.3f} averaged over the three windows). Compare the grey '
                    f'zero-shot line with the aqua fine-tuned line. Bolt lacked domain skill, so fine-tuning helps '
                    f'on 89% of ATMs.</div>', unsafe_allow_html=True)
        render_plan(atm_bolt_best, o, 9.0, 56, ["chronos_bolt_small_zs", "chronos_bolt_small_ft", "lightgbm"],
                    key="cs4", band="chronos_bolt_small_ft")
    elif case == "ft_hurt":
        st.markdown(f'<div class="look"><b>What to look for:</b> at {atm_c2_worst} fine-tuning Chronos-2 hurts most '
                    f'(MASE +{-g_c2.min():.3f}). Watch the Christmas weeks: the fine-tuned model forgot how to read '
                    f'last year\'s holiday from the history, because the validation window had no holiday.</div>',
                    unsafe_allow_html=True)
        render_plan(atm_c2_worst, 0, 9.0, 56, ["chronos2_zs", "chronos2_ft", "chronos2_ft_lora"], key="cs5",
                    band="chronos2_zs")
    elif case == "parity":
        st.markdown(f'<div class="look"><b>What to look for:</b> stock-outs should not fall more often on small '
                    f'ATMs, which often serve cash-dependent customers. {atm_low} withdraws '
                    f'{TRAITS.volume.min():.1f} units a day, {atm_high} {TRAITS.volume.max():.1f}. Across all three '
                    f'windows, compare the stock-out rate at the 90% service target.</div>', unsafe_allow_html=True)
        models = [m for m in MODELS if m in FC]
        rows = []
        for atm_ in (atm_low, atm_high):
            i = ids.index(atm_)
            for m in models:
                yy = np.concatenate([y[i, c:c + config.HORIZON] for c in config.TEST_CUTOFFS])
                ll = np.concatenate([FC[m][o, i, :, 8] for o in range(3)])
                ob = ~np.isnan(yy)
                rows.append({"ATM": atm_, "Model": LABEL[m], "Stock-out rate %": 100 * np.mean(yy[ob] > ll[ob])})
        d = pd.DataFrame(rows)
        piv = d.pivot(index="Model", columns="ATM", values="Stock-out rate %").reindex([LABEL[m] for m in models])
        fig = go.Figure()
        fig.add_trace(go.Bar(y=piv.index, x=piv[atm_low], name=f"{atm_low} (smallest)", orientation="h",
                             marker_color="#84b9f3"))
        fig.add_trace(go.Bar(y=piv.index, x=piv[atm_high], name=f"{atm_high} (largest)", orientation="h",
                             marker_color="#1757ac"))
        fig.add_vline(x=10, line_dash="dash", line_color=TEXT2, annotation_text="10% target",
                      annotation_font=dict(size=11, color=TEXT2))
        fig.update_layout(barmode="group", yaxis=dict(autorange="reversed"))
        chart_block("Stock-out rate on the smallest and the largest ATM",
                    "Share of observed days with demand above the 0.9-quantile load, all 3 test windows (168 days).",
                    style(fig, 520, "", "stock-out rate (%)", hover="y unified"), piv.reset_index(), SRC_MAIN,
                    key="cs6", fmt={atm_low: "{:.1f}", atm_high: "{:.1f}"})
        st.caption("Network-wide, the stock-out-rate gap between low-, mid- and high-volume ATM groups is at most "
                   "3.2 percentage points for every model (Responsible AI page).")
    elif case == "sweep":
        st.markdown('<div class="look"><b>What to look for:</b> as stock-outs get more expensive, every model loads '
                    'a higher quantile and the cost rises. A model with better-calibrated upper quantiles rises '
                    'more slowly. Change the ATM and window to explore.</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        atm_ = c1.selectbox("ATM", ids, index=ids.index("NN5-042"), key="sw_atm")
        o = c2.selectbox("Window", list(WINDOWS), format_func=WINDOWS.get, key="sw_o")
        i = ids.index(atm_)
        c = config.TEST_CUTOFFS[o]
        actual = y[i, c:c + config.HORIZON]
        ratios = np.round(np.linspace(1, 9, 17), 2)
        fig = go.Figure()
        rows = {"Penalty": ratios}
        for m in std:
            costs = [metrics.newsvendor(actual, quantile_at(FC[m][o, i], r / (1 + r)), cu=r, co=1.0)["cost_rel"]
                     for r in ratios]
            rows[LABEL[m]] = costs
            fig.add_trace(go.Scatter(x=ratios, y=costs, name=LABEL[m], mode="lines+markers",
                                     line=dict(color=COLOR[m], width=2), marker=dict(size=8)))
        chart_block(f"Cost of the loading plan at {atm_} as the stock-out penalty rises",
                    f"{WINDOWS[o]}. x: how many times a unit of stock-out costs more than a unit of idle cash.",
                    style(fig, 420, "cost per unit of demand", "stock-out penalty (c_u / c_o)"),
                    pd.DataFrame(rows), SRC_MAIN, key="cs7")
    elif case == "hard":
        st.markdown(f'<div class="look"><b>What to look for:</b> {atm_hard} is the hardest ATM for the best model (LightGBM MASE 1.18 vs 0.80 overall): low '
                    f'volume, high volatility and many missing days. Wide intervals are the honest answer here; '
                    f'a planner should treat this machine with extra buffer or manual review.</div>',
                    unsafe_allow_html=True)
        render_plan(atm_hard, 0, 9.0, 56, std, key="cs8", band="chronos2_zs_cov")
    elif case == "outage":
        st.markdown('<div class="look"><b>What to look for:</b> the last two weeks of data are hidden from the model, as '
                    'in a feed failure. Foundation models degrade only slightly (1–6% across the network); LightGBM '
                    'degrades 15% because its key features are recent lags. Click run.</div>', unsafe_allow_html=True)
        if st.button("▶ Run live outage test", type="primary", key="run_out"):
            live_compare("NN5-042", config.TEST_CUTOFFS[0], 28, 9.0, "outage", key="cs9")
    elif case == "cold":
        st.markdown('<div class="look"><b>What to look for:</b> a brand-new ATM has only four weeks of history. A '
                    'zero-shot foundation model can still forecast it, whereas LightGBM needs a year of lags. With so '
                    'little history the model leans on the most recent weeks: at one ATM that can help or hurt, but '
                    'across the network short contexts cost accuracy (Chronos-2 test MASE 1.200 with 28 days vs 0.891 '
                    'with the full history), because the model cannot see last year\'s seasonality. Click run.</div>',
                    unsafe_allow_html=True)
        if st.button("▶ Run live cold-start test", type="primary", key="run_cold"):
            live_compare("NN5-042", config.TEST_CUTOFFS[0], 28, 9.0, "cold", key="cs10")


# =========================================================================== #
# Cash planner
# =========================================================================== #
elif page == "Cash planner":
    header("Decision tool", "Cash planner",
           "Pick an ATM, a planning window and how much worse a stock-out is than idle cash. Each model turns its "
           "probabilistic forecast into a loading plan (the newsvendor-optimal quantile), scored against what "
           "customers actually withdrew.")
    c1, c2, c3, c4 = st.columns([1, 1.7, 1.3, 1])
    atm = c1.selectbox("ATM", ids, index=ids.index("NN5-042"))
    origin = c2.selectbox("Planning window", list(WINDOWS), format_func=lambda o: f"{WINDOWS[o]} · {WINDOW_NOTE[o]}")
    ratio = c3.slider("Stock-out penalty (× idle cash)", 1.0, 9.0, 9.0, 0.5,
                      help="c_u / c_o. Optimal load = quantile τ = c_u / (c_u + c_o).")
    days = c4.slider("Days to plan", 7, config.HORIZON, 28, 7)
    chosen = st.multiselect("Models (up to 4 recommended for readability)", list(FC),
                            default=["ets", "lightgbm", "chronos2_zs_cov", "chronos2_ft"], format_func=LABEL.get)
    if not chosen:
        st.info("Select at least one model.")
        st.stop()
    band = st.radio("Shade the 80% interval of", chosen, horizontal=True, format_func=LABEL.get)
    render_plan(atm, origin, ratio, days, chosen, key="pl", band=band)
    st.caption("Zero or missing days are censored demand (the ATM was empty or broken) and are not scored. "
               "Learned models were frozen before 1 Dec 1997.")


# =========================================================================== #
# Leaderboard
# =========================================================================== #
elif page == "Leaderboard":
    header("Results", "Leaderboard",
           "Three rolling 56-day test windows × 111 ATMs. Lower is better except coverage (target 80%). "
           "Stock-out cost loads the 0.9 quantile (penalty 9).")
    fams = st.segmented_control("Model families", ["Baseline", "Zero-shot TSFM", "Fine-tuned TSFM"],
                                selection_mode="multi", default=["Baseline", "Zero-shot TSFM", "Fine-tuned TSFM"])
    fams = fams or ["Baseline", "Zero-shot TSFM", "Fine-tuned TSFM"]
    t = MAIN[MAIN.group.isin(fams)].copy().sort_values("MASE")
    k = st.columns(4)
    kpi(k[0], "Lowest 8-week error", t.iloc[0].label, f"MASE {t.iloc[0].MASE:.3f}")
    w1 = t.sort_values("MASE_h1-7").iloc[0]
    kpi(k[1], "Lowest week-1 error", w1.label, f"MASE {w1['MASE_h1-7']:.3f}")
    cs = t.sort_values("stockout_cost").iloc[0]
    kpi(k[2], "Cheapest cash plans", cs.label, f"cost {cs.stockout_cost:.3f} per unit demand")
    cal = t.assign(gap=(t.cov80 - 0.8).abs()).sort_values("gap").iloc[0]
    kpi(k[3], "Best-calibrated 80% interval", cal.label, f"covers {100 * cal.cov80:.1f}%")
    st.write("")
    show = t[["label", "group", "MASE", "sMAPE", "wQL", "cov80", "stockout_cost", "stockout_rate", "MASE_h1-7",
              "MASE_h29-56"]].copy()
    show["cov80"] *= 100
    show["stockout_rate"] *= 100
    show.columns = ["Model", "Family", "MASE", "sMAPE %", "wQL", "80% coverage %", "Stock-out cost",
                    "Stock-out rate %", "MASE week 1", "MASE weeks 5–8"]
    lower = ["MASE", "sMAPE %", "wQL", "Stock-out cost", "MASE week 1", "MASE weeks 5–8"]
    st.dataframe(show.style.format({c: "{:.3f}" for c in ["MASE", "wQL", "Stock-out cost", "MASE week 1", "MASE weeks 5–8"]}
                                   | {"sMAPE %": "{:.2f}", "80% coverage %": "{:.1f}", "Stock-out rate %": "{:.1f}"})
                 .highlight_min(subset=lower, props="background-color:#e6f7e9;font-weight:700"),
                 width="stretch", hide_index=True, height=min(40 + 35 * len(show), 470))
    st.caption("Green cells: best in column. MASE < 1 beats a seasonal-naive forecast fitted in-sample.")

    keep = [k_ for k_ in MODELS if k_ in FC and MODELS[k_][1] in fams]
    a, b = st.columns(2)
    with a:
        hz = table("horizon_results.csv").set_index("label")
        buckets = ["MASE_h1-7", "MASE_h8-14", "MASE_h15-28", "MASE_h29-56"]
        xs = ["days 1–7", "8–14", "15–28", "29–56"]
        fig = go.Figure()
        for m in keep:
            fig.add_trace(go.Scatter(x=xs, y=hz.loc[LABEL[m], buckets], name=LABEL[m], mode="lines+markers",
                                     line=dict(color=COLOR[m], width=2, dash=DASH[m]), marker=dict(size=8)))
        df = hz.loc[[LABEL[m] for m in keep], buckets].reset_index()
        df.columns = ["Model"] + xs
        chart_block("Every model struggles in days 15–28: that is Christmas",
                    "MASE by horizon bucket.", style(fig, 440, "MASE"), df, "results/tables/horizon_results.csv",
                    key="lb_h")
    with b:
        cst = table("cost_sensitivity.csv", index_col=0)
        ratios = [1, 1.5, 2.33, 4, 9]
        fig = go.Figure()
        for m in keep:
            if LABEL[m] in cst.index:
                fig.add_trace(go.Scatter(x=ratios, y=cst.loc[LABEL[m]], name=LABEL[m], mode="lines+markers",
                                         line=dict(color=COLOR[m], width=2, dash=DASH[m]), marker=dict(size=8)))
        fig.update_xaxes(type="log", tickvals=ratios, ticktext=["1:1", "1.5:1", "2.3:1", "4:1", "9:1"])
        df = cst.loc[[LABEL[m] for m in keep if LABEL[m] in cst.index]].reset_index()
        df.columns = ["Model", "1:1", "1.5:1", "2.3:1", "4:1", "9:1"]
        chart_block("The ranking holds at every stock-out penalty",
                    "Newsvendor cost per unit of demand at the optimal quantile.",
                    style(fig, 440, "cost per unit demand", "stock-out : idle-cash cost"), df,
                    "results/tables/cost_sensitivity.csv", key="lb_c")

    sig = table("significance.csv")
    sig = sig[sig.model.isin([LABEL[m] for m in keep]) | sig.reference.isin([LABEL[m] for m in keep])]
    sig = sig.assign(Verdict=np.where(~sig.significant, "≈ no significant difference",
                                      np.where(sig.dMASE > 0, "✕ worse than reference", "✓ better than reference")))
    sig = sig.rename(columns={"model": "Model", "reference": "Reference", "dMASE": "ΔMASE", "ci_lo": "CI low",
                              "ci_hi": "CI high", "share_atms_better": "ATMs better"})
    sig["ATMs better"] = (100 * sig["ATMs better"]).round(0)
    st.markdown('<div class="chart-title">Are the differences real? Paired bootstrap over ATMs</div>'
                '<div class="chart-sub">ΔMASE &gt; 0: the model is worse than the reference. Significant when the '
                '95% confidence interval excludes zero.</div>', unsafe_allow_html=True)
    st.dataframe(sig[["Model", "Reference", "ΔMASE", "CI low", "CI high", "ATMs better", "Verdict"]].style
                 .format({"ΔMASE": "{:+.3f}", "CI low": "{:+.3f}", "CI high": "{:+.3f}", "ATMs better": "{:.0f}%"}),
                 width="stretch", hide_index=True, height=340)


# =========================================================================== #
# Fine-tuning
# =========================================================================== #
elif page == "Fine-tuning":
    header("Q2", "When does fine-tuning pay off?",
           "Validation said yes for every model. The test set said: only for the model that lacked domain skill.")
    a, b = st.columns([1.15, 1])
    with a:
        curves = {"chronos2_full_lr1e-05": ("Chronos-2 full FT", "chronos2_ft"),
                  "chronos2_lora_lr0.0001": ("Chronos-2 LoRA (r = 8)", "chronos2_ft_lora"),
                  "chronos_bolt_small_lr0.0001": ("Chronos-Bolt-Small FT", "chronos_bolt_small_ft")}
        fig, rows = go.Figure(), []
        for tag, (lab, m) in curves.items():
            p = TABLES / f"ft_curve_{tag}.csv"
            if p.exists():
                d = pd.read_csv(p)
                fig.add_trace(go.Scatter(x=d.step, y=d.val_mase, name=lab, mode="lines+markers",
                                         line=dict(color=COLOR[m], width=2), marker=dict(size=8)))
                rows += [{"Run": lab, "Step": s, "Validation MASE": v} for s, v in zip(d.step, d.val_mase)]
        v = table("validation_results.csv").set_index("model")
        fig.add_hline(y=v.loc["lightgbm", "val_MASE"], line_dash="dash", line_color=COLOR["lightgbm"],
                      annotation_text="LightGBM", annotation_position="bottom right",
                      annotation_font=dict(size=11, color=TEXT2))
        chart_block("On validation, fine-tuning looked decisive",
                    "Validation MASE (6 Oct – 30 Nov 1997) by fine-tuning step, batch 32.",
                    style(fig, 400, "validation MASE", "fine-tuning steps"), pd.DataFrame(rows),
                    "results/tables/ft_curve_*.csv", key="ft_v")
    with b:
        pairs = [("Chronos-Bolt-Small", "chronos_bolt_small_zs", "chronos_bolt_small_ft"),
                 ("Chronos-2", "chronos2_zs", "chronos2_ft"),
                 ("Chronos-2 LoRA", "chronos2_zs", "chronos2_ft_lora"),
                 ("Chronos-2 + calendar", "chronos2_zs_cov", "chronos2_ft_cov")]
        fig = go.Figure()
        for (nm, zs, ft) in pairs:
            z, f = M.loc[zs, "MASE"], M.loc[ft, "MASE"]
            colr = GOOD if f < z else CRIT
            fig.add_trace(go.Scatter(x=[z, f], y=[nm, nm], mode="lines", line=dict(color="#cfd4da", width=3),
                                     showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[z], y=[nm], mode="markers", marker=dict(size=13, color="#9aa0a6",
                                     line=dict(color="white", width=2)), name="zero-shot", showlegend=nm == "Chronos-2",
                                     hovertemplate=f"{nm} zero-shot: %{{x:.3f}}<extra></extra>"))
            fig.add_trace(go.Scatter(x=[f], y=[nm], mode="markers+text", text=["✓ better" if f < z else "✕ worse"],
                                     textposition="middle right", textfont=dict(color=colr, size=12),
                                     marker=dict(size=13, color=colr, symbol="diamond", line=dict(color="white", width=2)),
                                     name="fine-tuned", showlegend=nm == "Chronos-2",
                                     hovertemplate=f"{nm} fine-tuned: %{{x:.3f}}<extra></extra>"))
        fig.update_xaxes(range=[0.84, 1.04])
        df = pd.DataFrame([{"Model": nm, "Zero-shot MASE": M.loc[zs, "MASE"], "Fine-tuned MASE": M.loc[ft, "MASE"]}
                           for nm, zs, ft in pairs])
        chart_block("…on the test set it helped only Chronos-Bolt",
                    "Test MASE, zero-shot (grey) → fine-tuned (diamond).",
                    style(fig, 400, "", "test MASE", hover="closest"), df, SRC_MAIN, key="ft_t")

    seg = table("errors_by_segment.csv").set_index("model")
    show = [s for s in ["Chronos-Bolt-Small ZS", "Chronos-Bolt-Small FT", "Chronos-2 ZS", "Chronos-2 FT",
                        "Chronos-2 FT (LoRA)", "LightGBM (tuned)"] if s in seg.index]
    fig = go.Figure()
    for colname, shade in zip(seg.columns, ["#cce3fd", "#6aabf1", "#1757ac"]):
        fig.add_trace(go.Bar(x=show, y=seg.loc[show, colname], name=colname, marker_color=shade,
                             text=[f"{v:.2f}" for v in seg.loc[show, colname]], textposition="outside",
                             textfont=dict(color=TEXT2, size=11)))
    fig.update_layout(barmode="group")
    chart_block("Why? Fine-tuning traded Christmas for ordinary days",
                "Mean scaled error by type of day. Fine-tuned Chronos-2 is better on normal days (0.733 vs 0.748) "
                "but much worse at Christmas (2.45 vs 2.05). LoRA softens it (2.35).",
                style(fig, 420, "mean scaled error"), seg.loc[show].reset_index(), "results/tables/errors_by_segment.csv",
                key="ft_s")
    c = st.columns(3)
    card(c[0], "What happened", "<p>Better on normal days, worse at Christmas. The average hides a trade-off that "
         "matters most in the week that costs most.</p>")
    card(c[1], "Why validation missed it", "<p>The validation window (Oct–Nov) contains <b>no bank holiday</b>, so "
         "choosing steps on it rewarded fitting ordinary weeks and could not see the forgetting.</p>")
    card(c[2], "Rule of thumb", "<p>Fine-tune when the base model lacks domain skill. For a strong base model, "
         "<b>validate on a window that contains the events that matter</b>.</p>")
    st.write("")
    allr = table("all_results.csv").set_index("model")
    ctx = [28, 56, 112, 224, 448]
    pts = [(cx, allr.loc[f"chronos2_zs_ctx{cx}", "MASE"]) for cx in ctx if f"chronos2_zs_ctx{cx}" in allr.index]
    pts.append((700, allr.loc["chronos2_zs", "MASE"]))
    fig = go.Figure(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines+markers", name="Chronos-2 ZS",
                               line=dict(color=COLOR["chronos2_zs"], width=2), marker=dict(size=9)))
    fig.add_vline(x=365, line_dash="dot", line_color="#9aa0a6", annotation_text="1 year of context",
                  annotation_font=dict(size=11, color=TEXT2))
    fig.update_xaxes(type="log", tickvals=[28, 56, 112, 224, 448, 700], ticktext=["28", "56", "112", "224", "448", "all"])
    chart_block("Did Chronos-2 memorise NN5? No: it needs last year's Christmas in view",
                "Test MASE by context length. Its pre-training corpus includes NN5, but the error only drops once the "
                "context contains the previous Christmas, so it reads the pattern rather than recalling it.",
                style(fig, 320, "test MASE", "context length (days)", legend=False),
                pd.DataFrame(pts, columns=["Context (days; 700 = all)", "Test MASE"]), "results/tables/all_results.csv",
                key="ft_c")


# =========================================================================== #
# Responsible AI
# =========================================================================== #
elif page == "Responsible AI":
    header("Governance", "Responsible AI check",
           "How could the system fail, who would notice, and what happens then? Calibration, service parity, "
           "robustness and explainability, with the model card.")
    tabs = st.tabs(["🎯 Calibration", "⚖️ Service parity", "🧱 Robustness", "🔍 Explainability", "🚨 Failure modes",
                    "🪪 Model card"])
    with tabs[0]:
        rel = table("reliability.csv", index_col=0)
        rel.columns = rel.columns.astype(float)
        pick = ["lightgbm", "chronos2_zs_cov", "chronos2_ft", "ets"]
        fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect calibration",
                                   line=dict(color="#cfd4da", dash="dash", width=1.5)))
        for m in pick:
            fig.add_trace(go.Scatter(x=rel.columns, y=rel.loc[LABEL[m]], name=LABEL[m], mode="lines+markers",
                                     line=dict(color=COLOR[m], width=2), marker=dict(size=8)))
        fig.add_vrect(x0=0.86, x1=0.94, fillcolor="rgba(244,114,48,0.07)", line_width=0,
                      annotation_text="the loading quantile", annotation_font=dict(size=11, color=TEXT2))
        df = rel.loc[[LABEL[m] for m in pick]].reset_index().rename(columns={"index": "Model"})
        df.columns = [str(c_) for c_ in df.columns]
        chart_block("Zero-shot quantiles are close to honest; LightGBM's top quantile is too low",
                    "Observed share of demand below each forecast quantile (on the diagonal = calibrated).",
                    style(fig, 440, "observed share below quantile", "nominal quantile level"), df,
                    "results/tables/reliability.csv", key="ra_cal")
        st.markdown('<span class="status warn">⚠ action</span> LightGBM\'s 0.9 quantile covers 87% (stock-out rate 12.7% '
                    'instead of 10%): recalibrate it, e.g. conformally, before use.', unsafe_allow_html=True)
    with tabs[1]:
        par = table("service_parity_volume.csv")
        par = par[par.model.isin([LABEL[m] for m in MODELS])].sort_values("max_gap_pp")
        fig = go.Figure()
        for colname, lab, shade in [("low", "low-volume ATMs", "#b6d5f8"), ("mid", "mid-volume", "#519ced"),
                                    ("high", "high-volume", "#1757ac")]:
            fig.add_trace(go.Bar(y=par.model, x=100 * par[colname], name=lab, orientation="h", marker_color=shade))
        fig.add_vline(x=10, line_dash="dash", line_color=TEXT2, annotation_text="10% target",
                      annotation_font=dict(size=11, color=TEXT2))
        fig.update_layout(barmode="group")
        df = par.assign(**{c_: 100 * par[c_] for c_ in ["low", "mid", "high"]}).rename(
            columns={"model": "Model", "low": "Low %", "mid": "Mid %", "high": "High %", "max_gap_pp": "Gap (pp)"})
        chart_block("No ATM group is systematically under-served",
                    "Stock-out rate at the 0.9 quantile by ATM volume tercile. Largest gap: 3.2 points (AutoETS); "
                    "LightGBM 0.8.", style(fig, 560, "", "stock-out rate (%)", hover="y unified"), df,
                    "results/tables/service_parity_volume.csv", key="ra_par",
                    fmt={"Low %": "{:.1f}", "Mid %": "{:.1f}", "High %": "{:.1f}", "Gap (pp)": "{:.2f}"})
        st.caption("NN5 has no location data, so socio-economic fairness cannot be tested directly; volume is the proxy.")
    with tabs[2]:
        rb = table("robustness.csv")
        fig = go.Figure()
        for colname, lab, shade in [("outage14_change_pct", "14-day data outage", "#1757ac"),
                                    ("spike_change_pct", "×5 entry error", "#519ced"),
                                    ("sparse10_change_pct", "10% days missing", "#b6d5f8")]:
            fig.add_trace(go.Bar(x=rb.label, y=rb[colname].clip(upper=80), name=lab, marker_color=shade,
                                 text=[f"{v_:+.1f}%" for v_ in rb[colname]], textposition="outside",
                                 textfont=dict(size=10, color=TEXT2)))
        fig.update_layout(barmode="group")
        df = rb[["label", "clean", "outage14_change_pct", "spike_change_pct", "sparse10_change_pct"]].rename(
            columns={"label": "Model", "clean": "Clean MASE", "outage14_change_pct": "Outage %",
                     "spike_change_pct": "Spike %", "sparse10_change_pct": "Missing %"})
        chart_block("Foundation models shrug off data faults; LightGBM does not",
                    "Change in MASE vs clean input (bars capped at +80%; labels show the true value).",
                    style(fig, 440, "MASE change (%)"), df, "results/tables/robustness.csv", key="ra_rb",
                    fmt={"Clean MASE": "{:.3f}", "Outage %": "{:+.1f}", "Spike %": "{:+.1f}", "Missing %": "{:+.1f}"})
        st.markdown('<span class="status warn">⚠ action</span> Screen the most recent two weeks of input before using '
                    'LightGBM, or switch to a foundation model when the feed is damaged. Try it live in '
                    '<b>Case studies → 9</b>.', unsafe_allow_html=True)
    with tabs[3]:
        sh = table("shap_lightgbm.csv").head(12).iloc[::-1]
        fig = go.Figure(go.Bar(x=sh.mean_abs_shap, y=sh.feature, orientation="h", marker_color=COLOR["lightgbm"],
                               text=[f"{v_:.3f}" for v_ in sh.mean_abs_shap], textposition="outside",
                               textfont=dict(size=11, color=TEXT2)))
        chart_block("Calendar knowledge drives the best model",
                    "Mean |SHAP| of LightGBM's median model (TreeSHAP). Without calendar features its MASE rises "
                    "from 0.799 to 0.964.", style(fig, 440, "", "mean |SHAP|", legend=False, hover="y unified"),
                    sh.iloc[::-1].rename(columns={"feature": "Feature", "mean_abs_shap": "Mean |SHAP|"}),
                    "results/tables/shap_lightgbm.csv", key="ra_shap")
        st.caption("sw_mean4: mean of the last four same-weekday values · holiday_dist: days to the nearest bank "
                   "holiday · lag_364: same day last year.")
    with tabs[4]:
        items = [("Rare or shifted events", "A holiday on an unusual date, a strike or a local event not in recent "
                  "history makes the forecast under-load.", "Customers first; then the cash team sees emergency "
                  "replenishments.", "Holiday overrides, calendar covariates, human review of holiday weeks."),
                 ("Censored-demand feedback loop", "A stock-out day records less than true demand; retraining on it "
                  "teaches the model to under-load.", "Slowly, through rising stock-out rates.",
                  "Treat stock-out days as censored (as here); log machine-empty events."),
                 ("Silent drift", "Card payments replace cash, so forecasts drift upward and idle cash grows.",
                  "Treasury, through the cost of carry.", "Weekly monitoring of stock-out rate (target 10%) and idle "
                  "cash; retrain or fall back outside a control band."),
                 ("Over-trust in a foundation model", "Excellent on ordinary weeks, wrong in the one week that "
                  "matters; fine-tuning made it worse here.", "Nobody, if only averages are reported.",
                  "Holiday-aware validation and segment-level reporting."),
                 ("Data-feed failure", "Missing recent history degrades lag-based models (LightGBM −15%).",
                  "Operations, if data-quality checks run before forecasting.", "Automatic fallback to a foundation "
                  "model or seasonal profile.")]
        st.dataframe(pd.DataFrame(items, columns=["Failure", "How it happens", "Who would notice", "What then"]),
                     width="stretch", hide_index=True)
    with tabs[5]:
        mc = [("Recommended system", "Tuned global LightGBM quantile model for 2–8 weeks; zero-shot Chronos-2 with "
               "calendar covariates for week 1 and for ATMs with little history. Fallback: AutoETS."),
              ("Intended use", "Decision support for daily ATM cash loading and short-term liquidity planning, with a "
               "human planner approving loads, especially around holidays."),
              ("Out of scope", "Fully automated loading without review; other markets without re-validation; intraday."),
              ("Training data", "NN5: 111 UK ATMs, 18 Mar 1996 – 30 Nov 1997 for frozen models; zero and missing days "
               "treated as censored demand."),
              ("Evaluation data", "Three non-overlapping 56-day windows, 1 Dec 1997 – 17 May 1998."),
              ("Metrics", f"Test MASE {M.loc['lightgbm', 'MASE']:.3f} (LightGBM) / {M.loc['chronos2_zs_cov', 'MASE']:.3f} "
               f"(Chronos-2 + calendar); stock-out cost {M.loc['lightgbm', 'stockout_cost']:.3f} / "
               f"{M.loc['chronos2_zs_cov', 'stockout_cost']:.3f} per unit of demand at penalty 9."),
              ("Limitations", "1990s UK data; one Christmas in training history; daily newsvendor as a proxy for "
               "multi-day replenishment; LightGBM's upper quantile under-covers; possible contamination of Chronos-2."),
              ("Ethical considerations", "Stock-outs hurt cash-dependent customers (older, unbanked, rural); monitor "
               "stock-out rates per ATM group; keep humans in the loop for holidays.")]
        st.dataframe(pd.DataFrame(mc, columns=["Field", "Model card"]), width="stretch", hide_index=True)


# =========================================================================== #
# Live lab
# =========================================================================== #
elif page == "Live lab":
    header("Live inference", "Live lab",
           "Run Amazon Chronos-Bolt-Small live: no training, just the series. Forecast any ATM from any date, "
           "stress-test it, or upload your own daily series.")
    mode = st.segmented_control("Experiment", ["Forecast", "Outage test", "Cold-start test", "Upload your data"],
                                default="Forecast")
    mode = mode or "Forecast"
    if mode in ("Forecast", "Outage test", "Cold-start test"):
        c1, c2, c3, c4 = st.columns(4)
        atm = c1.selectbox("ATM", ids, index=ids.index("NN5-042"), key="ll_atm")
        d0 = c2.date_input("Planning date", value=dates[config.TEST_CUTOFFS[0]].date(),
                           min_value=dates[120].date(), max_value=dates[-8].date(), key="ll_d")
        horizon = c3.slider("Days ahead", 7, 56, 28, 7, key="ll_h")
        ratio = c4.slider("Stock-out penalty", 1.0, 9.0, 9.0, 0.5, key="ll_r")
        cut = int(np.searchsorted(dates, pd.Timestamp(d0)))
        horizon = min(horizon, len(dates) - cut)
        if mode != "Forecast":
            if st.button("▶ Run", type="primary", key="ll_run2"):
                live_compare(atm, cut, horizon, ratio, "outage" if mode == "Outage test" else "cold", key="ll_cmp")
        elif st.button("▶ Run forecast", type="primary", key="ll_run"):
            ok, err = chronos_available()
            if not ok:
                st.error(f"Chronos could not be loaded here ({err}).")
                st.stop()
            i = ids.index(atm)
            t0 = time.time()
            q = live_forecast(y[i, :cut], horizon)
            secs = time.time() - t0
            tau = ratio / (1 + ratio)
            fut = dates[cut:cut + horizon]
            actual = y[i, cut:cut + horizon]
            load = quantile_at(q, tau)
            nv = metrics.newsvendor(actual, load, cu=ratio, co=1.0)
            k = st.columns(4)
            kpi(k[0], "Inference", f"{secs:.2f} s", "CPU, zero-shot")
            kpi(k[1], "Cash to load", f"{load.sum():,.0f}", f"over {horizon} days at τ = {tau:.2f}")
            kpi(k[2], "Cost", f"{nv['cost_rel']:.3f}", "per unit of demand")
            kpi(k[3], "Stock-out days", f"{int(np.nansum(actual > load))}", f"of {int((~np.isnan(actual)).sum())}")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=list(fut) + list(fut[::-1]), y=list(q[:, 8]) + list(q[::-1, 0]), fill="toself",
                                     fillcolor="rgba(37,125,224,0.10)", line=dict(width=0), name="80% interval",
                                     hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=dates[cut - 63:cut], y=y[i, cut - 63:cut], name="history",
                                     line=dict(color="#b8b8b8", width=1.5)))
            fig.add_trace(go.Scatter(x=fut, y=q[:, 4], name="median forecast", line=dict(color=SLOT[0], width=2)))
            fig.add_trace(go.Scatter(x=fut, y=load, name=f"load (τ = {tau:.2f})", line=dict(color=SLOT[1], width=2)))
            fig.add_trace(go.Scatter(x=fut, y=actual, name="actual withdrawals", mode="lines+markers",
                                     line=dict(color=TEXT, width=2), marker=dict(size=8, line=dict(color="white", width=2))))
            df = pd.DataFrame({"Date": fut.strftime("%a %d %b %Y"), "q10": q[:, 0], "Median": q[:, 4], "q90": q[:, 8],
                               "Load": load, "Actual": actual})
            chart_block(f"Live Chronos-Bolt forecast for {atm}", f"From {dates[cut].strftime('%d %b %Y')}, {horizon} days.",
                        style(fig, 440, "cash (NN5 units)"), df, "live inference", key="ll_f",
                        fmt={c_: "{:.1f}" for c_ in df.columns if c_ != "Date"})
    else:
        up = st.file_uploader("CSV with columns date,value (daily)", type="csv")
        st.download_button("⬇ Example file (NN5-042 history)",
                           pd.DataFrame({"date": dates[:config.TEST_CUTOFFS[0]].date,
                                         "value": y[ids.index("NN5-042"), :config.TEST_CUTOFFS[0]]})
                           .to_csv(index=False).encode(), "example_series.csv", "text/csv")
        horizon = st.slider("Days ahead", 7, 56, 28, 7, key="up_h")
        if up is not None:
            ok, err = chronos_available()
            if not ok:
                st.error(f"Chronos could not be loaded here ({err}).")
                st.stop()
            df = pd.read_csv(up)
            df.columns = [c_.lower().strip() for c_ in df.columns]
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date")
            s = df["value"].astype(float).to_numpy()
            q = live_forecast(s, horizon)
            fut = pd.date_range(df["date"].iloc[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=list(fut) + list(fut[::-1]), y=list(q[:, 8]) + list(q[::-1, 0]), fill="toself",
                                     fillcolor="rgba(37,125,224,0.10)", line=dict(width=0), name="80% interval"))
            fig.add_trace(go.Scatter(x=df["date"].iloc[-90:], y=s[-90:], name="your history",
                                     line=dict(color="#b8b8b8", width=1.5)))
            fig.add_trace(go.Scatter(x=fut, y=q[:, 4], name="median forecast", line=dict(color=SLOT[0], width=2)))
            out = pd.DataFrame({"date": fut.date, "q10": q[:, 0], "median": q[:, 4], "q90": q[:, 8]})
            chart_block("Forecast of your series", f"{horizon} days ahead, Chronos-Bolt-Small zero-shot.",
                        style(fig, 420, "value"), out, "your upload, live inference", key="up_f")
            st.download_button("⬇ Download forecast (CSV)", out.to_csv(index=False).encode(), "forecast.csv", "text/csv")


# =========================================================================== #
# About
# =========================================================================== #
else:
    header("Project", "About this project",
           "Cash and Liquidity Forecasting with Time-Series Foundation Models · AI in Financial Services, Project 10.")
    a, b = st.columns([1.25, 1])
    with a:
        st.markdown(f"""
**Author:** Anwar Gashaw · ID GSR/8817/18
MSc in Artificial Intelligence, School of Information Technology and Engineering, Addis Ababa University.
Instructor: Natnael Argaw (PhD).

**Deliverables**
- [4-page report with model card]({REPO}/blob/main/report/report.pdf)
- [Technical documentation: every stage in full]({REPO}/blob/main/report/technical_documentation.pdf)
- [Slides]({REPO}/blob/main/report/slides.pdf) and the [5-minute demo script]({REPO}/blob/main/DEMO.md)
- [Source code, data instructions and configs]({REPO})

**Job of finance.** Payments (positioning cash where customers need it), linked to Risk & insurance (liquidity).
Course task map: *signals and forecasting* → time-series foundation models.

**Reproducibility.** Fixed seeds (42), pinned versions, and every forecast behind every number is stored in the
repository; `run_all.ps1` re-runs the full pipeline on a CPU.

**Use of AI assistants.** An AI coding assistant (Claude, Anthropic) was used to write code, run the experiments
and draft the documentation. The author reviewed the design and is responsible for all code and claims.
""")
    with b:
        st.markdown("**The six challenges (C1–C6) and how this project answers them**")
        st.dataframe(pd.DataFrame({
            "Challenge": ["C1 Imbalance & asymmetric costs", "C2 Drift & adversaries", "C3 Delayed & biased labels",
                          "C4 Low signal-to-noise", "C5 Explainability & fairness", "C6 Latency, scale & privacy"],
            "Response": ["Quantile forecasts, newsvendor cost", "Rolling origins, frozen models, contamination probe",
                         "Zero days = censored demand, never scored", "Tuned baselines, paired bootstrap",
                         "TreeSHAP, calibration, service parity", "Latency for every model on CPU"]}),
            width="stretch", hide_index=True)
        tm = table("timing.csv")
        tm = tm[tm.model.isin(MODELS)].assign(Model=lambda d: d.model.map(LABEL))
        st.markdown("**Cost to forecast all 111 ATMs (CPU)**")
        st.dataframe(tm[["Model", "infer_s_all", "train_s_once"]].rename(
            columns={"infer_s_all": "Forecast (s)", "train_s_once": "Training (s)"}).style.format(
            {"Forecast (s)": "{:.2f}", "Training (s)": "{:.0f}"}, na_rep="–"), width="stretch", hide_index=True)
        st.markdown("**Data.** NN5 competition (Crone, 2008) via `autogluon/chronos_datasets`. **Models.** Chronos-Bolt "
                    "and Chronos-2 (Amazon, Apache-2.0).")

st.markdown('<div class="foot">ATM Cash Planner · Project 10 · Anwar Gashaw (GSR/8817/18) · Addis Ababa University · '
            'Numbers come from the stored test-set forecasts and result tables in the public repository.</div>',
            unsafe_allow_html=True)
