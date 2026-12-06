"""Credit Default Risk dashboard (Streamlit).

Run locally:  streamlit run app.py
Reads the artifacts produced by the pipeline (run_all.bat / run_all.sh):
  models/xgb_best.joblib, reports/portfolio_scored.csv, reports/*.csv|json
"""
import base64
import json
import math
import os
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import shap
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from preprocess import BILL, DELAY, FEATURES, PAY_AMT, engineer  # noqa: E402

REPORTS = os.path.join(ROOT, "reports")
MODELS = os.path.join(ROOT, "models")
NT_TO_USD = 1 / 32.5          # same conversion the pipeline uses for the US$ figure

# ---------------------------------------------------------------- design tokens
PAPER, PAPER_DEEP, INK, INK_SOFT = "#E3E9E5", "#D3DDD7", "#1C2A3A", "#56656E"
GREEN, OCHRE, RUST, RED = "#2E5B4F", "#A8873A", "#B4552B", "#A11D1D"
TIER_ORDER = ["Low", "Medium", "High", "Critical"]
BAND_ORDER = ["<50k", "50k-150k", "150k-300k", "300k+"]
AGE_ORDER = ["<30", "30-39", "40-49", "50+"]
TIER_COLORS = {"Low": GREEN, "Medium": OCHRE, "High": RUST, "Critical": RED}
STAMP_TEXT = {"Low": "Approved", "Medium": "Monitor", "High": "Review", "Critical": "Refer to collections"}
FEATURE_NAMES = {
    "TOTAL_DELAY": "Months late, summed", "PAY_1": "Months late, latest", "PAY_2": "Months late, Aug",
    "PAY_3": "Months late, Jul", "PAY_4": "Months late, Jun", "PAY_5": "Months late, May", "PAY_6": "Months late, Apr",
    "AVG_UTILIZATION": "Credit used", "LIMIT_BAL": "Credit limit", "PAY_TO_BILL": "Share of bill repaid",
    "AGE": "Age", "SEX": "Sex", "EDUCATION": "Education", "MARRIAGE": "Marital status",
    **{f"BILL_AMT{i}": f"Bill, month {i}" for i in range(1, 7)},
    **{f"PAY_AMT{i}": f"Paid, month {i}" for i in range(1, 7)},
}

st.set_page_config(page_title="Default risk ledger", page_icon="▦", layout="wide")


# ---------------------------------------------------------------- guilloche (banknote line work)
@st.cache_data
def guilloche_uri() -> str:
    """Layered hypotrochoid rosette, the security pattern printed on cheques and notes."""
    w, h, cx, cy = 1400, 520, 1190, 260
    paths = []
    specs = [(180, 7, 128, 0.34, GREEN), (172, 11, 120, 0.28, INK), (190, 13, 96, 0.22, GREEN),
             (150, 9, 110, 0.20, INK), (200, 17, 140, 0.16, OCHRE)]
    for R, r, d, op, col in specs:
        k = (R - r) / r
        n = 2600
        turns = r / math.gcd(R, r)
        pts = []
        for i in range(n + 1):
            t = 2 * math.pi * turns * i / n
            x = cx + (R - r) * math.cos(t) + d * math.cos(k * t)
            y = cy + (R - r) * math.sin(t) - d * math.sin(k * t)
            pts.append(f"{x:.1f},{y:.1f}")
        paths.append(f'<path d="M{" L".join(pts)}" fill="none" stroke="{col}" '
                     f'stroke-opacity="{op}" stroke-width="0.7"/>')
    # fine wave band along the bottom, like a cheque border
    for j in range(9):
        pts = [f"{x},{h - 40 + j * 3 + 6 * math.sin(x / 22 + j * 0.6):.1f}" for x in range(0, w + 1, 6)]
        paths.append(f'<path d="M{" L".join(pts)}" fill="none" stroke="{INK}" stroke-opacity="0.12" stroke-width="0.6"/>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
           f'preserveAspectRatio="xMaxYMid slice">{"".join(paths)}</svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Anybody:wdth,wght@50..150,300..900&family=Public+Sans:wght@400;500;600&display=swap');
:root { --paper:%(PAPER)s; --paper-deep:%(PAPER_DEEP)s; --ink:%(INK)s; --ink-soft:%(INK_SOFT)s; --red:%(RED)s; }
html, body, .stApp, [data-testid="stMarkdownContainer"], .stApp p, .stApp label, .stApp input, .stApp button {
  font-family: 'Public Sans', system-ui, sans-serif; color: var(--ink);
}
.stApp { background: var(--paper); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], footer, #MainMenu, [data-testid="stDecoration"] { display: none !important; }
.block-container { padding-top: 1.2rem; max-width: 1320px; }
h1, h2, h3 { font-family: 'Anybody', sans-serif !important; color: var(--ink) !important; letter-spacing: 0; }
h3 { font-variation-settings: 'wdth' 110; font-weight: 700 !important; font-size: 1.35rem !important; }

/* sidebar: the ink side of the note */
[data-testid="stSidebar"] { background: var(--ink); }
[data-testid="stSidebar"] * { color: #DCE5E0 !important; }
[data-testid="stSidebar"] .brand { font-family:'Anybody',sans-serif; font-variation-settings:'wdth' 140;
  font-weight: 850; font-size: 1.65rem; line-height: 1; margin: .2rem 0 .4rem; color: #fff !important; }
[data-testid="stSidebar"] .brand-sub { font-size: .85rem; opacity: .7; margin-bottom: 1.4rem; line-height:1.45; }
[data-testid="stSidebar"] span[data-baseweb="tag"] { background: rgba(255,255,255,.14) !important; border-radius: 2px !important; }
[data-testid="stSidebar"] [data-baseweb="select"] > div { background: rgba(255,255,255,.05) !important; border: 1px solid rgba(255,255,255,.2) !important; border-radius: 2px; }
[data-testid="stSidebar"] [data-baseweb="select"] svg { fill: #DCE5E0; }

/* hero */
.hero { position: relative; margin: 0 -1rem 0; padding: 2.6rem 2.2rem 2.2rem;
  background: url('%(GUILLOCHE)s') right center / cover no-repeat, var(--paper-deep);
  border-top: 3px solid var(--ink); border-bottom: 1px solid rgba(28,42,58,.25); }
.hero .lede { font-family:'Anybody',sans-serif; font-variation-settings:'wdth' 72; font-weight: 500;
  font-size: 1.05rem; color: var(--ink-soft); margin: 0 0 .5rem; }
.hero .loss { font-family:'Anybody',sans-serif; font-variation-settings:'wdth' 150; font-weight: 900;
  font-size: clamp(3.2rem, 8.5vw, 7.6rem); line-height: .86; color: var(--ink);
  font-variant-numeric: tabular-nums; margin: 0; }
.strip { margin: 0 -1rem 1.8rem; padding: 1.3rem 2.2rem 1.4rem; border-bottom: 1px solid rgba(28,42,58,.25); }
.hero .claim { font-family:'Anybody',sans-serif; font-variation-settings:'wdth' 88; font-weight: 600;
  font-size: clamp(1.15rem, 2.2vw, 1.7rem); line-height: 1.2; max-width: 30ch; margin: .9rem 0 .4rem; }
.figures { display: flex; flex-wrap: wrap; gap: 0; }
.figures .f { padding: 0 1.8rem 0 0; margin-right: 1.8rem; border-right: 1px solid rgba(28,42,58,.22); }
.figures .f:last-child { border-right: 0; }
.figures .n { font-family:'Anybody',sans-serif; font-variation-settings:'wdth' 62; font-weight: 750;
  font-size: 2.1rem; line-height: 1; font-variant-numeric: tabular-nums; }
.figures .c { font-size: .82rem; color: var(--ink-soft); margin-top: .3rem; max-width: 18ch; line-height:1.35; }

/* tabs: plain words with an ink rule under the active one */
.stTabs [data-baseweb="tab-list"] { gap: 2rem; border-bottom: 1px solid rgba(28,42,58,.2); }
.stTabs [data-baseweb="tab"] { padding: .4rem 0; background: none; }
.stTabs [data-baseweb="tab"] p { font-family:'Anybody',sans-serif; font-variation-settings:'wdth' 95;
  font-weight: 600; font-size: 1.02rem; color: var(--ink-soft); }
.stTabs [aria-selected="true"] p { color: var(--ink); }
.stTabs [data-baseweb="tab-highlight"] { background: var(--ink); height: 3px; }
.stTabs [data-baseweb="tab-border"] { display:none; }

/* tier ledger */
.tiers { display: grid; grid-template-columns: repeat(4, 1fr); border-top: 3px solid var(--ink); margin: .6rem 0 1.6rem; }
.tier { padding: 1rem 1.1rem 1.2rem 0; border-right: 1px solid rgba(28,42,58,.18); margin-right: 1.1rem; }
.tier:last-child { border-right: 0; }
.tier .name { font-family:'Anybody',sans-serif; font-weight: 750; font-variation-settings:'wdth' 120; font-size: 1.2rem; }
.tier .rate { font-family:'Anybody',sans-serif; font-variation-settings:'wdth' 58; font-weight: 800;
  font-size: 3.4rem; line-height: 1; font-variant-numeric: tabular-nums; margin: .3rem 0; }
.tier .meta { font-size: .85rem; color: var(--ink-soft); line-height: 1.5; }
@media (max-width: 760px) { .tiers { grid-template-columns: repeat(2, 1fr); } .hero { padding: 2rem 1.2rem; }
  .strip { padding: 1.2rem; } .figures { display: grid; grid-template-columns: 1fr 1fr; gap: 1.2rem; }
  .figures .f { border: 0; margin: 0; padding: 0; } }

/* buttons */
[data-testid="stFormSubmitButton"] button, .stDownloadButton button {
  background: var(--ink) !important; color: #fff !important; border: 0; border-radius: 2px;
  font-family:'Anybody',sans-serif; font-variation-settings:'wdth' 110; font-weight: 700; padding: .6rem 1.4rem; }
[data-testid="stFormSubmitButton"] button p, .stDownloadButton button p { color:#fff !important; }
button:focus-visible { outline: 3px solid %(OCHRE)s !important; outline-offset: 2px; }
[data-testid="stForm"] { border: 1px solid rgba(28,42,58,.25); border-radius: 2px; background: rgba(255,255,255,.35); }

/* the stamp: the one piece of motion, triggered by scoring */
.verdict { display:flex; align-items:center; gap: 2.4rem; flex-wrap: wrap; margin: 1.4rem 0 .6rem; }
.verdict .pd { font-family:'Anybody',sans-serif; font-variation-settings:'wdth' 150; font-weight: 900;
  font-size: clamp(3.6rem, 8vw, 6.4rem); line-height: .9; font-variant-numeric: tabular-nums; }
.verdict .pdc { color: var(--ink-soft); font-size: .9rem; margin-top:.35rem; }
.stamp { --c: var(--red); display:inline-block; padding: .55rem 1.2rem; border: 4px double var(--c); color: var(--c);
  font-family:'Anybody',sans-serif; font-variation-settings:'wdth' 125; font-weight: 900; font-size: 1.9rem;
  text-transform: uppercase; letter-spacing: .04em; transform: rotate(-7deg); opacity: .88;
  mix-blend-mode: multiply; animation: stamp .42s cubic-bezier(.2,1.6,.4,1) both; }
.stamp small { display:block; font-size: .78rem; font-variation-settings:'wdth' 100; font-weight:700; letter-spacing:.02em; }
@keyframes stamp { from { transform: rotate(-16deg) scale(2.4); opacity: 0; } to { transform: rotate(-7deg) scale(1); opacity: .88; } }
@media (prefers-reduced-motion: reduce) { .stamp { animation: none; } }
.note { font-size: .88rem; color: var(--ink-soft); max-width: 70ch; line-height: 1.55; }
</style>
""" % dict(PAPER=PAPER, PAPER_DEEP=PAPER_DEEP, INK=INK, INK_SOFT=INK_SOFT, RED=RED, OCHRE=OCHRE,
           GUILLOCHE=guilloche_uri())
st.markdown(CSS, unsafe_allow_html=True)

# Plotly template in the same inks
pio.templates["ledger"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Public Sans, sans-serif", color=INK, size=13),
    title=dict(font=dict(family="Anybody, sans-serif", size=17, color=INK), x=0, xanchor="left", y=.98, yanchor="top"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[INK, OCHRE, GREEN, RUST, RED, INK_SOFT],
    xaxis=dict(showgrid=False, automargin=True, tickangle=0, linecolor=INK, ticks="outside", tickcolor=INK, zeroline=False),
    yaxis=dict(gridcolor="rgba(28,42,58,.10)", zeroline=False, linecolor="rgba(0,0,0,0)", automargin=True),
    legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=56, r=16, t=84, b=40), hoverlabel=dict(font_family="Public Sans")))
pio.templates.default = "ledger"


def chart(fig, height=380):
    fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


# ---------------------------------------------------------------- data loading
@st.cache_resource
def load_model():
    model = joblib.load(os.path.join(MODELS, "xgb_best.joblib"))
    return model, shap.TreeExplainer(model)


@st.cache_data
def load_portfolio():
    df = pd.read_csv(os.path.join(REPORTS, "portfolio_scored.csv"))
    df["risk_tier"] = pd.Categorical(df["risk_tier"], TIER_ORDER, ordered=True)
    df["credit_band"] = pd.Categorical(df["credit_band"], BAND_ORDER, ordered=True)
    df["age_group"] = pd.Categorical(df["age_group"], AGE_ORDER, ordered=True)
    return df


@st.cache_data
def load_reports():
    with open(os.path.join(REPORTS, "metrics.json")) as f:
        metrics = json.load(f)
    comp = pd.read_csv(os.path.join(REPORTS, "model_comparison.csv"))
    shap_imp = pd.read_csv(os.path.join(REPORTS, "shap_importance.csv"))
    return metrics, comp, shap_imp


model, explainer = load_model()
pf = load_portfolio()
metrics, comp, shap_imp = load_reports()

# PD cut-offs that separate the tiers in the scored portfolio (tiers are percentile based)
TIER_CUTS = pf.groupby("risk_tier", observed=True)["PD"].min().reindex(TIER_ORDER)


def tier_for(pd_value: float) -> str:
    tier = "Low"
    for name in TIER_ORDER[1:]:
        if pd_value >= TIER_CUTS[name]:
            tier = name
    return tier


def money(nt: float) -> str:
    usd = nt * NT_TO_USD
    if usd >= 1e6:
        return f"${usd/1e6:,.1f}M"
    if usd >= 1e4:
        return f"${usd/1e3:,.0f}k"
    return f"${usd:,.0f}"


# ---------------------------------------------------------------- sidebar filters
with st.sidebar:
    st.markdown('<div class="brand">Default<br>risk ledger</div>'
                '<div class="brand-sub">30,000 credit-card accounts scored for the chance '
                'they miss next month\'s payment.</div>', unsafe_allow_html=True)
    tiers = st.multiselect("Risk tier", TIER_ORDER, TIER_ORDER)
    band_opts = [b for b in BAND_ORDER if b in set(pf["credit_band"])]
    bands = st.multiselect("Credit limit", band_opts, band_opts)
    age_opts = [a for a in AGE_ORDER if a in set(pf["age_group"])]
    ages = st.multiselect("Age group", age_opts, age_opts)
    lgd = st.slider("Share of the bill lost on default", 0.1, 1.0, 1.0, 0.05,
                    help="Loss given default. 100% assumes nothing is ever recovered, an upper bound; "
                         "70% is closer to what banks usually see.")
    st.caption("Amounts are in US dollars, converted from New Taiwan dollars.")

view = pf[pf["risk_tier"].isin(tiers) & pf["credit_band"].isin(bands) & pf["age_group"].isin(ages)].copy()
if view.empty:
    st.markdown("### No accounts match these filters")
    st.markdown('<p class="note">Add a tier, limit band or age group back in the sidebar to see results.</p>',
                unsafe_allow_html=True)
    st.stop()
view["EL_adj"] = view["PD"] * view["exposure"] * lgd

# ---------------------------------------------------------------- hero
el, exp = view["EL_adj"].sum(), view["exposure"].sum()
s = view.sort_values("PD", ascending=False)
top_n = max(int(len(s) * 0.2), 1)
caught = s["DEFAULT"].head(top_n).sum() / max(s["DEFAULT"].sum(), 1)
st.markdown(f"""
<section class="hero">
  <p class="lede">Expected loss next month, {len(view):,} accounts</p>
  <p class="loss">{money(el)}</p>
  <p class="claim">of {money(exp)} in current bills is likely to go unpaid.</p>
</section>
<div class="strip"><div class="figures">
    <div class="f"><div class="n">{view['DEFAULT'].mean():.1%}</div><div class="c">of these accounts actually defaulted</div></div>
    <div class="f"><div class="n">{(view['risk_tier'] == 'Critical').sum():,}</div><div class="c">accounts in the critical tier</div></div>
    <div class="f"><div class="n">{caught:.0%}</div><div class="c">of defaulters sit in the riskiest fifth</div></div>
    <div class="f"><div class="n">{metrics['benchmark']['XGBoost (tuned)']['roc_auc']:.3f}</div><div class="c">ROC-AUC on held-out accounts</div></div>
</div></div>""", unsafe_allow_html=True)

tab_over, tab_tiers, tab_watch, tab_score, tab_model = st.tabs(
    ["Portfolio", "Risk tiers", "Watch list", "Score a customer", "How the model works"])

# ---------------------------------------------------------------- portfolio
with tab_over:
    l, r = st.columns(2, gap="large")
    with l:
        by_band = (view.groupby("credit_band", observed=True).agg(default_rate=("DEFAULT", "mean"), avg_pd=("PD", "mean"))
                   .reset_index())
        fig = go.Figure([go.Bar(x=by_band["credit_band"], y=by_band["default_rate"], name="Defaulted",
                                marker_color=INK, text=by_band["default_rate"].map("{:.0%}".format),
                                textposition="outside"),
                         go.Scatter(x=by_band["credit_band"], y=by_band["avg_pd"], name="Model's average PD",
                                    mode="lines+markers", line=dict(color=OCHRE, width=3), marker=dict(size=9))])
        fig.update_layout(title="Smaller limits default more often", yaxis_tickformat=".0%")
        chart(fig)
    with r:
        by_delay = (view.assign(PAY_1=view["PAY_1"].clip(-2, 4)).groupby("PAY_1")
                    .agg(n=("PD", "size"), default_rate=("DEFAULT", "mean")).reset_index())
        labels = {-2: "No<br>balance", -1: "Paid<br>in full", 0: "Paying<br>minimum", 1: "1 month<br>late", 2: "2", 3: "3", 4: "4+"}
        colors = [GREEN if v <= 0 else (OCHRE if v == 1 else RED) for v in by_delay["PAY_1"]]
        fig = go.Figure(go.Bar(x=by_delay["PAY_1"].map(labels), y=by_delay["default_rate"], marker_color=colors,
                               text=by_delay["default_rate"].map("{:.0%}".format), textposition="outside",
                               customdata=by_delay["n"], hovertemplate="%{x}: %{y:.1%} of %{customdata:,} accounts<extra></extra>"))
        fig.update_layout(title="Two months late is where it breaks", yaxis_tickformat=".0%")
        chart(fig)

    l, r = st.columns(2, gap="large")
    with l:
        fig = go.Figure()
        for flag, name, col in [(0, "Paid", GREEN), (1, "Defaulted", RED)]:
            fig.add_histogram(x=view.loc[view["DEFAULT"] == flag, "PD"], name=name, nbinsx=50,
                              marker_color=col, opacity=.75)
        fig.update_layout(barmode="overlay", title="Defaulters score higher", xaxis_title="Predicted PD",
                          xaxis_tickformat=".0%")
        chart(fig)
    with r:
        by_age = view.groupby("age_group", observed=True).agg(el=("EL_adj", "sum")).reset_index()
        fig = go.Figure(go.Bar(x=by_age["age_group"], y=by_age["el"] * NT_TO_USD, marker_color=INK,
                               text=by_age["el"].map(money), textposition="outside"))
        fig.update_layout(title="Where the expected loss sits by age", yaxis_tickprefix="$", yaxis_tickformat=".2s")
        chart(fig)

# ---------------------------------------------------------------- tiers
with tab_tiers:
    t = (view.groupby("risk_tier", observed=True)
         .agg(customers=("PD", "size"), avg_PD=("PD", "mean"), rate=("DEFAULT", "mean"),
              exposure=("exposure", "sum"), el=("EL_adj", "sum")).reset_index())
    total_el = t["el"].sum()
    cells = "".join(
        f'<div class="tier"><div class="name" style="color:{TIER_COLORS[row.risk_tier]}">{row.risk_tier}</div>'
        f'<div class="rate">{row.rate:.0%}</div>'
        f'<div class="meta">actually defaulted<br>{row.customers:,} accounts, model PD {row.avg_PD:.0%}<br>'
        f'{money(row.el)} expected loss, {row.el / total_el:.0%} of the total</div></div>'
        for row in t.itertuples())
    st.markdown(f'<div class="tiers">{cells}</div>', unsafe_allow_html=True)

    cap = s["DEFAULT"].cumsum().values / max(s["DEFAULT"].sum(), 1)
    pct = np.arange(1, len(s) + 1) / len(s)
    step = max(len(s) // 400, 1)
    fig = go.Figure([
        go.Scatter(x=[0, 1], y=[0, 1], name="Reviewing at random", line=dict(color=INK_SOFT, dash="dot", width=1.5)),
        go.Scatter(x=pct[::step], y=cap[::step], name="Reviewing by model score", line=dict(color=INK, width=3.5),
                   fill="tonexty", fillcolor="rgba(161,29,29,.08)")])
    fig.add_vline(x=.2, line=dict(color=RED, width=1))
    fig.add_annotation(x=.2, y=caught, text=f"Review the top 20%, catch {caught:.0%} of defaulters",
                       showarrow=True, arrowcolor=RED, ax=120, ay=40, font=dict(color=RED, size=13))
    fig.update_layout(title="How much a review team gets from ranking by score",
                      xaxis_title="Accounts reviewed, riskiest first", yaxis_title="Defaulters caught",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    chart(fig, 440)

# ---------------------------------------------------------------- watch list
with tab_watch:
    st.markdown("### Accounts with the largest expected loss")
    st.markdown('<p class="note">Sorted by expected loss, so a large bill with a moderate PD can outrank a small '
                'bill that is almost certain to default.</p>', unsafe_allow_html=True)
    n = st.slider("Accounts to show", 10, 500, 50)
    top = view.sort_values("EL_adj", ascending=False).head(n).copy()
    top["exposure_usd"] = top["exposure"] * NT_TO_USD
    top["el_usd"] = top["EL_adj"] * NT_TO_USD
    top["limit_usd"] = top["LIMIT_BAL"] * NT_TO_USD
    st.dataframe(
        top[["customer_id", "risk_tier", "PD", "el_usd", "exposure_usd", "limit_usd", "PAY_1", "TOTAL_DELAY",
             "AVG_UTILIZATION", "DEFAULT"]],
        hide_index=True, width="stretch", height=520,
        column_config={
            "customer_id": st.column_config.NumberColumn("Account", format="%d"),
            "risk_tier": "Tier",
            "PD": st.column_config.ProgressColumn("Chance of default", format="percent", min_value=0, max_value=1),
            "el_usd": st.column_config.NumberColumn("Expected loss", format="$%.0f"),
            "exposure_usd": st.column_config.NumberColumn("Current bill", format="$%.0f"),
            "limit_usd": st.column_config.NumberColumn("Limit", format="$%.0f"),
            "PAY_1": st.column_config.NumberColumn("Months late now"),
            "TOTAL_DELAY": st.column_config.NumberColumn("Months late, 6 mo total"),
            "AVG_UTILIZATION": st.column_config.NumberColumn("Credit used", format="%.2f"),
            "DEFAULT": st.column_config.CheckboxColumn("Defaulted"),
        })
    st.download_button("Download these accounts as CSV", view.drop(columns="EL_adj").to_csv(index=False),
                       "portfolio_filtered.csv", "text/csv")

# ---------------------------------------------------------------- scorer
with tab_score:
    st.markdown("### Score a customer")
    st.markdown('<p class="note">Enter the profile and the last six months of statements, most recent first. '
                'Months late: −2 no balance, −1 paid in full, 0 paying the minimum, 1 to 8 months behind. '
                'Amounts are in New Taiwan dollars, as in the source data.</p>', unsafe_allow_html=True)
    with st.form("score"):
        a, b, c3, d, e = st.columns(5)
        limit = a.number_input("Credit limit (NT$)", 10_000, 1_000_000, 120_000, 10_000)
        age = b.number_input("Age", 21, 79, 35)
        sex = c3.selectbox("Sex", [1, 2], format_func=lambda v: {1: "Male", 2: "Female"}[v])
        edu = d.selectbox("Education", [1, 2, 3, 4], index=1,
                          format_func=lambda v: {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}[v])
        mar = e.selectbox("Marital status", [1, 2, 3], index=1,
                          format_func=lambda v: {1: "Married", 2: "Single", 3: "Other"}[v])
        hist = pd.DataFrame({"Month": ["September", "August", "July", "June", "May", "April"],
                             "Months late": [0] * 6,
                             "Bill (NT$)": [50_000, 48_000, 46_000, 44_000, 42_000, 40_000],
                             "Paid (NT$)": [2_000] * 6})
        hist = st.data_editor(hist, hide_index=True, width="stretch", disabled=["Month"],
                              column_config={"Months late": st.column_config.NumberColumn(min_value=-2, max_value=8, step=1)})
        go_btn = st.form_submit_button("Score customer")

    if go_btn:
        row = {"LIMIT_BAL": limit, "SEX": sex, "EDUCATION": edu, "MARRIAGE": mar, "AGE": age}
        for i in range(6):
            row[DELAY[i]] = int(hist["Months late"].iloc[i])
            row[BILL[i]] = float(hist["Bill (NT$)"].iloc[i])
            row[PAY_AMT[i]] = float(hist["Paid (NT$)"].iloc[i])
        X = engineer(pd.DataFrame([row]))[FEATURES]
        p = float(model.predict_proba(X)[0, 1])
        tier = tier_for(p)
        exposure = max(row["BILL_AMT1"], 0)
        share_lower = (pf["PD"] < p).mean()
        st.markdown(f"""
        <div class="verdict">
          <div><div class="pd">{p:.0%}</div>
               <div class="pdc">chance of default next month, riskier than {share_lower:.0%} of the portfolio.<br>
               Expected loss {money(p * exposure * lgd)} on a {money(exposure)} bill.</div></div>
          <div class="stamp" style="--c:{TIER_COLORS[tier]}">{STAMP_TEXT[tier]}<small>{tier} risk tier</small></div>
        </div>""", unsafe_allow_html=True)

        sv = explainer.shap_values(X)[0]
        contrib = (pd.DataFrame({"feature": FEATURES, "value": X.iloc[0].values, "shap": sv})
                   .assign(abs=lambda d: d["shap"].abs()).sort_values("abs", ascending=False).head(8)[::-1])
        contrib["label"] = [f"{FEATURE_NAMES.get(f, f)}  ({v:,.2f})".replace(".00)", ")")
                            for f, v in zip(contrib["feature"], contrib["value"])]
        fig = go.Figure(go.Bar(x=contrib["shap"], y=contrib["label"], orientation="h",
                               marker_color=np.where(contrib["shap"] > 0, RED, GREEN)))
        fig.add_vline(x=0, line=dict(color=INK, width=1))
        fig.update_layout(title="What moved the score: red pushes it up, green pulls it down",
                          xaxis_title="Contribution to the score (log-odds)")
        chart(fig, 420)

# ---------------------------------------------------------------- model
with tab_model:
    tuned = metrics["benchmark"]["XGBoost (tuned)"]
    MODEL_NAMES = {"LogisticRegression": "Logistic<br>regression", "RandomForest": "Random<br>forest",
                   "XGBoost (untuned)": "XGBoost<br>default", "XGBoost (tuned)": "XGBoost<br>tuned"}
    figs = [(f"{tuned['roc_auc']:.3f}", "ROC-AUC on 6,000 held-out accounts"),
            (f"{metrics['gini']:.3f}", "Gini coefficient"),
            (f"{tuned['recall']:.0%}", "of actual defaulters flagged"),
            (f"{tuned['precision']:.0%}", "of flagged accounts went on to default")]
    st.markdown('<div class="figures" style="margin:.6rem 0 1.4rem">' + "".join(
        f'<div class="f"><div class="n">{n}</div><div class="c">{c}</div></div>' for n, c in figs) + "</div>",
        unsafe_allow_html=True)
    l, r = st.columns(2, gap="large")
    with l:
        fig = go.Figure()
        for metric, name, col in [("roc_auc", "ROC-AUC", INK), ("recall", "Recall", OCHRE), ("f1", "F1", GREEN)]:
            fig.add_bar(x=comp["model"].map(MODEL_NAMES), y=comp[metric], name=name, marker_color=col,
                        text=comp[metric].map("{:.2f}".format), textposition="outside")
        fig.update_layout(barmode="group", title="Four models tried, tuned XGBoost kept", yaxis_range=[0, 1])
        chart(fig, 420)
    with r:
        top = shap_imp.head(8)[::-1]
        fig = go.Figure(go.Bar(x=top["mean_abs_shap"], y=top["feature"].map(lambda f: FEATURE_NAMES.get(f, f)),
                               orientation="h", marker_color=INK))
        fig.update_layout(title="What the model leans on most", xaxis_title="Average impact on the score")
        chart(fig, 420)
    st.markdown(f'<p class="note">XGBoost with {metrics["best_params"]["n_estimators"]} trees of depth '
                f'{metrics["best_params"]["max_depth"]}, chosen by a 5-fold grid search on F1. Defaulters are '
                f'weighted {metrics["scale_pos_weight"]:.1f}× during training so the model does not ignore them, '
                f'which pushes predicted PDs above the observed default rate.</p>', unsafe_allow_html=True)
    with st.expander("Charts from the analysis pipeline"):
        imgs = [f for f in sorted(os.listdir(REPORTS)) if f.endswith(".png")]
        cols = st.columns(2)
        for i, f in enumerate(imgs):
            cols[i % 2].image(os.path.join(REPORTS, f), caption=f.replace("_", " ").removesuffix(".png"))
