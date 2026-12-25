"""Credit Default Risk dashboard (Streamlit).

Run locally:  streamlit run app.py
Reads the artifacts produced by the pipeline (run_all.bat / run_all.sh):
  models/xgb_best.joblib, reports/portfolio_scored.csv, reports/*.csv|json
Look and feel lives in ui/: tokens and Plotly template (theme.py), page CSS (styles.css),
custom widgets (widgets.py, components/).
"""
import importlib
import json
import os
import sys
import threading
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from preprocess import BILL, DELAY, FEATURES, PAY_AMT, engineer, load_dataset  # noqa: E402
from ui import widgets  # noqa: E402
from ui.theme import TIER_ORDER, TOKENS, alpha, css, gradient_defs, template, tier_colors  # noqa: E402

REPORTS = os.path.join(ROOT, "reports")
MODELS = os.path.join(ROOT, "models")
NT_TO_USD = 1 / 32.5          # same conversion the pipeline uses for the US$ figure

BAND_ORDER = ["<50k", "50k-150k", "150k-300k", "300k+"]
AGE_ORDER = ["<30", "30-39", "40-49", "50+"]
VERDICT = {"Low": "Approved", "Medium": "Monitor", "High": "Review", "Critical": "Refer to collections"}
SEX = {1: "Male", 2: "Female"}
EDU = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}
MAR = {1: "Married", 2: "Single", 3: "Other"}
REPAY = {-2: "No balance", -1: "Paid in full", 0: "Paying minimum", 1: "1 month late"}
MONTHS = ["September", "August", "July", "June", "May", "April"]
FEATURE_NAMES = {
    "TOTAL_DELAY": "Months late, summed", "PAY_1": "Months late, latest", "PAY_2": "Months late, Aug",
    "PAY_3": "Months late, Jul", "PAY_4": "Months late, Jun", "PAY_5": "Months late, May", "PAY_6": "Months late, Apr",
    "AVG_UTILIZATION": "Credit used", "LIMIT_BAL": "Credit limit", "PAY_TO_BILL": "Share of bill repaid",
    "AGE": "Age", "SEX": "Sex", "EDUCATION": "Education", "MARRIAGE": "Marital status",
    **{f"BILL_AMT{i}": f"Bill, month {i}" for i in range(1, 7)},
    **{f"PAY_AMT{i}": f"Paid, month {i}" for i in range(1, 7)},
}
PAGES = [
    dict(id="portfolio", label="Portfolio", icon='<rect width="7" height="9" x="3" y="3" rx="1"/><rect width="7" height="5" x="14" y="3" rx="1"/><rect width="7" height="9" x="14" y="12" rx="1"/><rect width="7" height="5" x="3" y="16" rx="1"/>'),
    dict(id="tiers", label="Risk tiers", icon='<path d="M12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83zM2 12a1 1 0 0 0 .58.91l8.6 3.91a2 2 0 0 0 1.65 0l8.58-3.9A1 1 0 0 0 22 12M2 17a1 1 0 0 0 .58.91l8.6 3.91a2 2 0 0 0 1.65 0l8.58-3.9A1 1 0 0 0 22 17"/>'),
    dict(id="watch", label="Watch list", icon='<path d="M2.06 12.35a1 1 0 0 1 0-.7 10.75 10.75 0 0 1 19.88 0 1 1 0 0 1 0 .7 10.75 10.75 0 0 1-19.88 0"/><circle cx="12" cy="12" r="3"/>'),
    dict(id="score", label="Score a customer", icon='<path d="m12 14 4-4M3.34 19a10 10 0 1 1 17.32 0"/>'),
    dict(id="model", label="How the model works", icon='<rect width="8" height="8" x="3" y="3" rx="2"/><path d="M7 11v4a2 2 0 0 0 2 2h4"/><rect width="8" height="8" x="13" y="13" rx="2"/>'),
]
PAGE_IDS = [p["id"] for p in PAGES]

st.set_page_config(page_title="Default Risk Ledger", page_icon=":material/monitoring:", layout="wide",
                   initial_sidebar_state="auto")
ss = st.session_state


# ---------------------------------------------------------------- data loading
@st.cache_resource(show_spinner=False)
def load_model():
    import shap  # slow import, only needed once a customer is scored
    model = joblib.load(os.path.join(MODELS, "xgb_best.joblib"))
    return model, shap.TreeExplainer(model)


@st.cache_resource(show_spinner=False)
def warm_up():
    """Import the scoring libraries in the background, once per server, so the scorer opens quickly."""
    threading.Thread(target=lambda: (importlib.import_module("xgboost"), importlib.import_module("shap")), daemon=True).start()
    return True


@st.cache_data(show_spinner=False)
def load_portfolio():
    df = pd.read_csv(os.path.join(REPORTS, "portfolio_scored.csv"))
    df["risk_tier"] = pd.Categorical(df["risk_tier"], TIER_ORDER, ordered=True)
    df["credit_band"] = pd.Categorical(df["credit_band"], BAND_ORDER, ordered=True)
    df["age_group"] = pd.Categorical(df["age_group"], AGE_ORDER, ordered=True)
    return df


@st.cache_data(show_spinner=False)
def load_reports():
    with open(os.path.join(REPORTS, "metrics.json")) as f:
        metrics = json.load(f)
    comp = pd.read_csv(os.path.join(REPORTS, "model_comparison.csv"))
    shap_imp = pd.read_csv(os.path.join(REPORTS, "shap_importance.csv"))
    return metrics, comp, shap_imp


@st.cache_data(show_spinner=False)
def load_statements():
    """Full six-month history per customer; row i belongs to customer_id i + 1."""
    return load_dataset()[FEATURES]


# ---------------------------------------------------------------- state
def reset_filters():
    ss.f_tier, ss.f_band, ss.f_age, ss.f_lgd = list(TIER_ORDER), list(BAND_ORDER), list(AGE_ORDER), 1.0
    ss.nonce = ss.get("nonce", 0) + 1          # remounts charts so no stale selection survives


if "f_tier" not in ss:
    reset_filters()
    ss.theme = "light" if st.query_params.get("theme") == "light" else "dark"
    asked = st.query_params.get("page")
    ss.page = asked if asked in PAGE_IDS else "portfolio"

PRESETS = {
    "Steady payer": dict(late=[0] * 6, bill=[50_000, 48_000, 46_000, 44_000, 42_000, 40_000], paid=[2_000] * 6),
    "Slipping behind": dict(late=[2, 1, 0, 0, 0, 0], bill=[72_000, 70_000, 66_000, 61_000, 57_000, 52_000],
                            paid=[0, 1_500, 2_500, 2_500, 2_500, 2_500]),
    "Pays in full": dict(late=[-1] * 6, bill=[9_000, 11_000, 8_000, 10_000, 9_500, 8_500],
                         paid=[11_000, 8_000, 10_000, 9_500, 8_500, 9_000]),
}


def apply_history(late, bill, paid):
    for i in range(6):
        ss[f"sc_l{i}"], ss[f"sc_b{i}"], ss[f"sc_p{i}"] = int(late[i]), int(bill[i]), int(paid[i])


def apply_preset():
    if ss.get("sc_preset"):
        apply_history(**PRESETS[ss.sc_preset])
        ss.sc_loaded = None


if "sc_limit" not in ss:
    ss.update(sc_limit=120_000, sc_age=35, sc_sex=1, sc_edu=2, sc_mar=2, sc_loaded=None, wl_n=50,
              sc_preset="Steady payer", heat_metric="Default rate", donut_metric="Expected loss",
              sim_pd=1.25, sim_exp=0, sim_lgd=ss.f_lgd, sim_top=10, sim_eff=30, cap_top=20)
    apply_history(**PRESETS["Steady payer"])
for key in [k for k in ss if k.startswith(("sc_", "sim_", "wl_n", "heat_", "donut_", "cap_"))]:
    ss[key] = ss[key]                          # keep page inputs alive while another page is showing


def open_page(widget_key):
    page = ss[widget_key].page
    if page in PAGE_IDS:
        ss.page = page
        st.query_params["page"] = page


def toggle_theme():
    ss.theme = "light" if ss.theme == "dark" else "dark"
    st.query_params["theme"] = ss.theme


def isolate(state_key, order, value):
    """Cross-filter: show one value, or bring them all back if it is already alone."""
    ss[state_key] = list(order) if value is None or ss[state_key] == [value] else [value]


T = TOKENS[ss.theme]
TIER_COLORS = tier_colors(ss.theme)
TEMPLATE = template(ss.theme)
st.html(css(ss.theme))
st.html('<div class="ambient" aria-hidden="true"><i></i><i></i><b></b><u></u></div>')
widgets.defs(key="defs", data=gradient_defs(ss.theme))

skeleton = st.empty()
if "booted" not in ss:
    skeleton.html('<div class="sk" style="height:64px"></div><div class="sk" style="height:300px;margin-top:1rem"></div>'
                  '<div class="skg">' + '<div class="sk" style="height:180px"></div>' * 4 + "</div>")
pf = load_portfolio()
metrics, comp, shap_imp = load_reports()
ss.booted = True
skeleton.empty()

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


# ---------------------------------------------------------------- page building blocks
def header(title, sub=""):
    st.html(f'<div class="ch"><h3>{title}</h3>{f"<p>{sub}</p>" if sub else ""}</div>')


def insight(text):
    st.html(f'<p class="insight">{text}</p>')


def chart(fig, key, alt, height=310, on_select=None):
    fig.update_layout(template=TEMPLATE, height=height, uirevision=key)
    extra = dict(on_select=on_select, selection_mode="points") if on_select else {}
    st.plotly_chart(fig, width="stretch", theme=None, key=key, alt=alt,
                    config=dict(displaylogo=False, scrollZoom=False,
                                modeBarButtonsToRemove=["lasso2d", "select2d", "autoScale2d", "toImage"]), **extra)


def on_bar_click(state_key, order, chart_key, nonce):
    """Callback for a chart click. A click still in flight when the filters were reset is ignored."""
    def run():
        if nonce == ss.nonce:
            points = ss[chart_key].selection.points
            isolate(state_key, order, points[0].get("x") if points else None)
    return run


def card(name):
    return st.container(key=f"card_{name}")


def page_head(title, text):
    st.html(f'<div class="phead"><h2>{title}</h2><p class="note">{text}</p></div>')


# ---------------------------------------------------------------- sidebar
def filter_head(label, chosen, total):
    st.html(f'<div class="fhead"><span>{label}</span><em class="{"on" if chosen != total else ""}">{chosen} of {total}</em></div>')


with st.sidebar:
    st.html('<div class="brand"><i></i><div><strong>Default Risk Ledger</strong><span>Credit-card portfolio risk</span></div></div>')
    widgets.nav(key="nav_side", data=dict(items=PAGES, active=ss.page, horizontal=False),
                on_page_change=lambda: open_page("nav_side"))
    band_opts = [b for b in BAND_ORDER if b in set(pf["credit_band"])]
    age_opts = [a for a in AGE_ORDER if a in set(pf["age_group"])]
    filter_head("Risk tier", len(ss.f_tier), len(TIER_ORDER))
    tiers = st.pills("Risk tier", TIER_ORDER, selection_mode="multi", key="f_tier", label_visibility="collapsed")
    filter_head("Credit limit (NT$)", len(ss.f_band), len(band_opts))
    bands = st.pills("Credit limit", band_opts, selection_mode="multi", key="f_band", label_visibility="collapsed")
    filter_head("Age group", len(ss.f_age), len(age_opts))
    ages = st.pills("Age group", age_opts, selection_mode="multi", key="f_age", label_visibility="collapsed")
    lgd = st.slider("Share of the bill lost on default", 0.1, 1.0, step=0.05, key="f_lgd",
                    help="Loss given default. 100% assumes nothing is ever recovered, an upper bound; "
                         "70% is closer to what banks usually see.")
    is_default = (len(tiers), len(bands), len(ages), lgd) == (len(TIER_ORDER), len(band_opts), len(age_opts), 1.0)
    st.button("Reset all", key="reset_btn", on_click=reset_filters, disabled=is_default, width="stretch")
    st.html('<div class="side-note">30,000 credit-card accounts scored for the chance they miss next month\'s '
            'payment. Amounts are in US dollars, converted from New Taiwan dollars, unless marked NT$.</div>')

IN = dict(risk_tier=pf["risk_tier"].isin(tiers), credit_band=pf["credit_band"].isin(bands),
          age_group=pf["age_group"].isin(ages))


def select(skip=None):
    """Accounts passing every filter except `skip`, so a chart can still show the values its own filter excludes."""
    mask = np.logical_and.reduce([m for name, m in IN.items() if name != skip])
    out = pf[mask].copy()
    out["EL_adj"] = out["PD"] * out["exposure"] * lgd
    return out


view = select()


def filtered_csv():
    return view.drop(columns="EL_adj").to_csv(index=False)


# ---------------------------------------------------------------- top bar
try:
    now = datetime.now(ZoneInfo(st.context.timezone))
except Exception:                              # browser time zone unknown
    now = datetime.now(timezone.utc)
with st.container(key="topbar", horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
    st.html(f"""<div class="tb"><h1>{next(p["label"] for p in PAGES if p["id"] == ss.page)}</h1>
      <span class="st" title="UCI Default of Credit Card Clients, Taiwan. A fixed research dataset, not a live feed.">Static dataset, Apr to Sep 2005</span>
      <span class="st">View recalculated <time>{now:%d %b %Y, %H:%M:%S %Z}</time></span></div>""", width="stretch")
    with st.container(horizontal=True, width="content", gap="small"):
        st.button("Light" if ss.theme == "dark" else "Dark", key="theme_btn", on_click=toggle_theme,
                  help="Switch colour theme")
        st.download_button("Export CSV", filtered_csv, "portfolio_filtered.csv", "text/csv", key="export_btn",
                           on_click="ignore", disabled=view.empty, help="Download the accounts matching the current filters")
with st.container(key="topnav"):
    widgets.nav(key="nav_top", data=dict(items=PAGES, active=ss.page, horizontal=True),
                on_page_change=lambda: open_page("nav_top"))

if view.empty and ss.page not in ("score", "model"):
    with card("empty"):
        header("No accounts match these filters",
               "Add a tier, limit band or age group back in the sidebar, or start over with every account.")
        st.button("Show all accounts", on_click=reset_filters)
    st.stop()

# ---------------------------------------------------------------- shared figures
s = view.sort_values("PD", ascending=False)
el, exp = view["EL_adj"].sum(), view["exposure"].sum()
total_def = max(s["DEFAULT"].sum(), 1)
top_n = max(int(len(s) * 0.2), 1)
caught = s["DEFAULT"].head(top_n).sum() / total_def
tuned = metrics["benchmark"]["XGBoost (tuned)"]
t = (view.groupby("risk_tier", observed=False)
     .agg(customers=("PD", "size"), avg_PD=("PD", "mean"), rate=("DEFAULT", "mean"),
          exposure=("exposure", "sum"), el=("EL_adj", "sum")).reset_index())
t["el_share"] = t["el"] / max(el, 1e-9)
present = t[t["customers"] > 0]


@st.cache_data(show_spinner=False, max_entries=64)
def density_grid(pd_values, bills):
    """Smoothed 2-D histogram of PD against log bill size, drawn as contour lines behind the hero."""
    h, _, _ = np.histogram2d(np.log10(bills.clip(1e2, 1e6)), pd_values, bins=[22, 44], range=[[2, 6], [0, 1]])
    k = np.array([1, 4, 7, 4, 1]) / 17
    for _ in range(2):
        h = np.apply_along_axis(lambda v: np.convolve(np.pad(v, 2, mode="edge"), k, "valid"), 0, h)
        h = np.apply_along_axis(lambda v: np.convolve(np.pad(v, 2, mode="edge"), k, "valid"), 1, h)
    h = np.sqrt(h[::-1])
    return (h / max(h.max(), 1e-9)).round(3).tolist()


def hero_and_kpis():
    weighted_pd = el / max(exp * lgd, 1e-9)
    severity = tier_for(weighted_pd)
    widgets.hero(
        key="hero", on_tier_change=lambda: isolate("f_tier", TIER_ORDER, ss.hero.tier),
        data=dict(el=el * NT_TO_USD, exposure=exp * NT_TO_USD, pct=el / max(exp, 1e-9), n=len(view), total=len(pf),
                  lgd=lgd, severity=severity, sevColor=TIER_COLORS[severity],
                  grid=density_grid(view["PD"].to_numpy(), view["exposure"].to_numpy()),
                  tiers=[dict(name=r.risk_tier, color=TIER_COLORS[r.risk_tier], el=r.el * NT_TO_USD,
                              share=r.el_share, n=int(r.customers)) for r in t.itertuples()]))
    deciles = [float(c.mean()) for c in np.array_split(s["DEFAULT"].to_numpy()[::-1], min(10, len(s)))]
    cum = np.concatenate([[0], s["DEFAULT"].cumsum() / total_def])
    curve = np.interp(np.linspace(0, 1, 41), np.linspace(0, 1, len(cum)), cum)
    rate, base = view["DEFAULT"].mean(), pf["DEFAULT"].mean()
    crit = int((view["risk_tier"] == "Critical").sum())
    vs = "" if len(view) == len(pf) else f", against {base:.1%} for the full portfolio"
    widgets.kpis(key="kpis", data=dict(cards=[
        dict(id="rate", label="Default rate", value=float(rate), fmt="pct1", color=T["blue"], bars=deciles,
             desc=f"of these accounts actually defaulted{vs}. Bars run from lowest to highest PD.",
             tip="Observed outcome in the dataset, not a prediction. Each bar is a tenth of the selected accounts, ordered by model PD."),
        dict(id="crit", label="Critical accounts", value=crit, fmt="int", color=TIER_COLORS["Critical"],
             desc=f"{crit / len(view):.1%} of the selection, carrying {t['el_share'].iloc[3]:.0%} of its expected loss.",
             parts=[dict(name=r.risk_tier, n=int(r.customers), share=r.customers / len(view),
                         color=TIER_COLORS[r.risk_tier]) for r in present.itertuples()],
             tip="Critical is the riskiest 5% of the full portfolio by model PD, so its size only changes when you filter."),
        dict(id="conc", label="Risk concentration", value=float(caught), fmt="pct0", color=T["violet"],
             curve=curve.round(4).tolist(), desc="of defaulters sit in the riskiest fifth. A random fifth would hold 20%.",
             tip="Measured on every selected account, including ones the model was trained on. The line marks the top 20% by PD."),
        dict(id="auc", label="ROC-AUC", value=tuned["roc_auc"], fmt="f3", color=T["cyan"],
             models=[dict(name=k, v=v["roc_auc"], on=k == "XGBoost (tuned)") for k, v in metrics["benchmark"].items()],
             desc="on 6,000 held-out accounts. A property of the model, so filters do not change it.",
             tip="The chance that a random defaulter scores higher than a random payer. 0.5 is a coin toss, 1.0 is perfect."),
    ]))


# ---------------------------------------------------------------- portfolio
# Python decides which bars are dimmed, so Plotly's own click styling is neutralised.
# textfont has to be present on both or Plotly throws when a labelled bar is clicked.
PICK = {k: dict(marker=dict(), textfont=dict(color=T["text"])) for k in ("selected", "unselected")}


def dimmed(values, chosen):
    return [1.0 if v in chosen else .28 for v in values]


@st.fragment
def heatmap_card():
    with card("heat"):
        header("Risk by credit limit and age", "Each cell is one group of accounts.")
        options = {"Default rate": ("DEFAULT", "mean"), "Average PD": ("PD", "mean"), "Expected loss": ("EL_adj", "sum")}
        metric = st.segmented_control("Heatmap measure", list(options), key="heat_metric", required=True,
                                      label_visibility="collapsed")
        g = view.groupby(["age_group", "credit_band"], observed=True)
        cell = g.agg(v=options[metric], n=("PD", "size")).reset_index()
        is_money = metric == "Expected loss"
        if is_money:
            cell["v"] *= NT_TO_USD
        z = cell.pivot(index="age_group", columns="credit_band", values="v")
        n = cell.pivot(index="age_group", columns="credit_band", values="n").fillna(0)
        fmt = (lambda v: money(v / NT_TO_USD)) if is_money else "{:.0%}".format
        label = [["" if pd.isna(v) else fmt(v) for v in r] for r in z.to_numpy()]
        low, high = (T["raised"], T["heat2"]) if is_money else (T["raised"], T["heat"])
        fig = go.Figure(go.Heatmap(
            z=z.to_numpy(), x=[str(c) for c in z.columns], y=[str(i) for i in z.index], text=label, customdata=n.to_numpy(),
            texttemplate="%{text}", textfont=dict(size=13, family="JetBrains Mono", color=T["text"]), xgap=4, ygap=4,
            colorscale=[[0, low], [1, high]], showscale=False,
            hovertemplate="Limit NT$%{x}, age %{y}<br><b>%{text}</b> " + metric.lower() + "<br>%{customdata:,} accounts<extra></extra>"))
        fig.update_layout(xaxis_title="Credit limit (NT$)", yaxis_title="Age", margin_t=8)
        fig.update_xaxes(type="category")
        fig.update_yaxes(type="category", showgrid=False)
        chart(fig, "heat", f"Heatmap of {metric.lower()} by credit limit and age group", 290)
        big = cell[cell["n"] >= 30]
        if big.empty:
            insight("Every group here has fewer than 30 accounts, too few to compare.")
        else:
            hi, lo = big.loc[big["v"].idxmax()], big.loc[big["v"].idxmin()]
            insight(f"Highest: age {hi.age_group} with limits of {hi.credit_band}, at <b>{fmt(hi.v)}</b>. "
                    f"Lowest: age {lo.age_group} with {lo.credit_band}, at <b>{fmt(lo.v)}</b>. Groups under 30 accounts are left out.")


@st.fragment
def donut_card():
    with card("donut"):
        header("Who holds the risk", "The same accounts, split by tier.")
        options = {"Expected loss": "el", "Exposure": "exposure", "Accounts": "customers"}
        metric = st.segmented_control("Donut measure", list(options), key="donut_metric", required=True,
                                      label_visibility="collapsed")
        v = present[options[metric]]
        shown = v if metric == "Accounts" else v * NT_TO_USD
        total = f"{v.sum():,.0f}" if metric == "Accounts" else money(v.sum())
        fig = go.Figure(go.Pie(
            labels=present["risk_tier"].astype(str), values=shown, hole=.7, sort=False, direction="clockwise",
            marker=dict(colors=[TIER_COLORS[x] for x in present["risk_tier"]], line=dict(color=T["surface"], width=3)),
            textinfo="percent", textposition="outside", texttemplate="%{percent:.0%}",
            textfont=dict(family="JetBrains Mono", size=12, color=T["text"]),
            hovertemplate="<b>%{label}</b><br>" + ("%{value:,} accounts" if metric == "Accounts" else "$%{value:,.0f}")
                          + "<br>%{percent}<extra></extra>"))
        fig.add_annotation(text=f"<b>{total}</b><br><span style='font-size:12px;color:{T['muted']}'>{metric.lower()}</span>",
                           showarrow=False, font=dict(family="JetBrains Mono", size=20, color=T["text"]))
        fig.update_layout(legend=dict(orientation="h", y=-.08, yanchor="top", x=.5, xanchor="center"),
                          margin=dict(t=20, b=10, l=30, r=30))
        chart(fig, "donut", f"Share of {metric.lower()} by risk tier", 290)
        top = present.loc[present["el"].idxmax()]
        insight(f"{top.risk_tier} risk accounts are <b>{top.customers / len(view):.0%}</b> of the selection and "
                f"<b>{top.el_share:.0%}</b> of its expected loss, the largest share of any tier.")


def page_portfolio():
    hero_and_kpis()
    n = ss.nonce
    l, r = st.columns(2, gap="medium")
    with l, card("band"):
        header("Default rate by credit limit", "Click a bar to filter the whole page. Click it again to bring the rest back.")
        g = select("credit_band").groupby("credit_band", observed=True).agg(
            rate=("DEFAULT", "mean"), avg_pd=("PD", "mean"), n=("PD", "size")).reset_index()
        x = g["credit_band"].astype(str)
        fig = go.Figure([
            go.Bar(x=x, y=g["rate"], name="Defaulted", marker=dict(color=T["blue"], opacity=dimmed(x, bands)),
                   text=g["rate"].map("{:.0%}".format), textposition="outside", cliponaxis=False, customdata=g["n"],
                   **PICK,
                   hovertemplate="<b>NT$%{x}</b><br>%{y:.1%} defaulted<br>%{customdata:,} accounts<extra></extra>"),
            go.Scatter(x=x, y=g["avg_pd"], name="Model's average PD", mode="lines+markers",
                       line=dict(color=T["cyan"], width=2.5, shape="spline"),
                       marker=dict(size=9, line=dict(color=T["surface"], width=2)),
                       hovertemplate="<b>NT$%{x}</b><br>%{y:.1%} average PD<extra></extra>")])
        fig.update_layout(yaxis_tickformat=".0%", xaxis_type="category", yaxis_rangemode="tozero")
        key = f"c_band_{n}"
        chart(fig, key, "Default rate and average PD by credit limit band",
              on_select=on_bar_click("f_band", BAND_ORDER, key, n))
        g = g[g["credit_band"].isin(bands)]
        hi, lo = g.loc[g["rate"].idxmax()], g.loc[g["rate"].idxmin()]
        insight(f"Limits of {hi.credit_band} default at <b>{hi.rate:.1%}</b>, against <b>{lo.rate:.1%}</b> for {lo.credit_band}. "
                "PD runs above the observed rate because defaulters are weighted up in training."
                if len(g) > 1 else f"Showing only limits of {hi.credit_band}: <b>{hi.rate:.1%}</b> of {hi.n:,} accounts defaulted.")
    with r, card("delay"):
        header("Default rate by latest repayment status", "How each account stood on its most recent statement.")
        d = (view.assign(PAY_1=view["PAY_1"].clip(-2, 4)).groupby("PAY_1")
             .agg(n=("PD", "size"), rate=("DEFAULT", "mean")).reset_index())
        labels = {-2: "No<br>balance", -1: "Paid<br>in full", 0: "Paying<br>minimum", 1: "1 month<br>late",
                  2: "2 months", 3: "3 months", 4: "4 or<br>more"}
        colors = [TIER_COLORS["Low"] if v <= 0 else TIER_COLORS["Medium"] if v == 1 else TIER_COLORS["Critical"] for v in d["PAY_1"]]
        fig = go.Figure(go.Bar(x=d["PAY_1"].map(labels), y=d["rate"], marker_color=colors,
                               text=d["rate"].map("{:.0%}".format), textposition="outside", cliponaxis=False, customdata=d["n"],
                               hovertemplate="%{y:.1%} defaulted<br>%{customdata:,} accounts<extra></extra>"))
        fig.update_layout(yaxis_tickformat=".0%", xaxis_type="category")
        chart(fig, "c_delay", "Default rate by latest repayment status")
        late = view["PAY_1"] >= 2
        if late.any() and (~late).any():
            a, b = view.loc[late, "DEFAULT"].mean(), view.loc[~late, "DEFAULT"].mean()
            insight(f"Accounts two or more months late default at <b>{a:.0%}</b>, against <b>{b:.0%}</b> for everyone else. "
                    f"They are <b>{late.mean():.0%}</b> of the selection.")
        else:
            insight("Every selected account is " + ("at least two months late." if late.all() else "less than two months late."))

    l, r = st.columns(2, gap="medium")
    with l, card("dist"):
        header("How scores separate payers from defaulters", "Drag across the chart to zoom, double-click to reset. Click a legend item to hide it.")
        edges = np.linspace(0, 1, 41)
        mid = (edges[:-1] + edges[1:]) / 2
        fig = go.Figure()
        for flag, name, col in [(0, "Paid", T["cyan"]), (1, "Defaulted", TIER_COLORS["Critical"])]:
            y = np.histogram(view.loc[view["DEFAULT"] == flag, "PD"], edges)[0]
            fig.add_scatter(x=mid, y=y, name=name, mode="lines", line=dict(color=col, width=2.2, shape="spline", smoothing=.6),
                            fill="tozeroy", fillgradient=dict(type="vertical", colorscale=[[0, alpha(col, 0)], [1, alpha(col, .42)]]),
                            hovertemplate="%{y:,} accounts")
        fig.update_layout(hovermode="x unified", xaxis=dict(title="Predicted PD", tickformat=".0%"), yaxis_title="Accounts")
        chart(fig, "c_dist", "Distribution of predicted PD for payers and defaulters")
        med = view.groupby("DEFAULT")["PD"].median()
        insight(f"The median defaulter scores <b>{med[1]:.0%}</b>, the median payer <b>{med[0]:.0%}</b>."
                if len(med) == 2 else "Only one outcome is present in this selection, so there is nothing to compare.")
    with r, card("age"):
        header("Expected loss by age group", "Click a bar to filter the whole page.")
        g = select("age_group").groupby("age_group", observed=True).agg(el=("EL_adj", "sum"), n=("PD", "size")).reset_index()
        x = g["age_group"].astype(str)
        fig = go.Figure(go.Bar(x=x, y=g["el"] * NT_TO_USD, marker=dict(color=T["violet"], opacity=dimmed(x, ages)),
                               text=g["el"].map(money), textposition="outside", cliponaxis=False, customdata=g["n"],
                               **PICK,
                               hovertemplate="<b>Age %{x}</b><br>$%{y:,.0f} expected loss<br>%{customdata:,} accounts<extra></extra>"))
        fig.update_layout(yaxis_tickprefix="$", yaxis_tickformat=".2s", xaxis_type="category")
        key_age = f"c_age_{n}"
        chart(fig, key_age, "Expected loss by age group", on_select=on_bar_click("f_age", AGE_ORDER, key_age, n))
        g = g[g["age_group"].isin(ages)]
        hi = g.loc[g["el"].idxmax()]
        insight(f"Ages {hi.age_group} carry <b>{hi.el / max(g['el'].sum(), 1e-9):.0%}</b> of expected loss with "
                f"<b>{hi.n / g['n'].sum():.0%}</b> of the accounts.")

    l, r = st.columns([1.25, 1], gap="medium")
    with l:
        heatmap_card()
    with r:
        donut_card()


# ---------------------------------------------------------------- tiers
@st.fragment
def capacity_card():
    with card("cap"):
        header("What ranking by score is worth to a review team", "Move the slider to match how many accounts the team can review.")
        share = st.slider("Accounts reviewed, riskiest first", 1, 100, key="cap_top", format="%d%%") / 100
        cap = s["DEFAULT"].cumsum().to_numpy() / total_def
        pct = np.arange(1, len(s) + 1) / len(s)
        got = cap[max(int(len(s) * share), 1) - 1]
        step = max(len(s) // 400, 1)
        fig = go.Figure([
            go.Scatter(x=[0, 1], y=[0, 1], name="Reviewing at random", mode="lines", line=dict(color=T["faint"], dash="dot", width=1.5),
                       hoverinfo="skip"),
            go.Scatter(x=np.r_[0, pct[::step], 1], y=np.r_[0, cap[::step], 1], name="Reviewing by model score", mode="lines",
                       line=dict(color=T["blue"], width=3), fill="tonexty", fillcolor=alpha(T["blue"], .13),
                       hovertemplate="Review %{x:.0%}, catch %{y:.0%}<extra></extra>"),
            go.Scatter(x=[share, share], y=[0, got], mode="lines+markers", showlegend=False, hoverinfo="skip",
                       line=dict(color=T["cyan"], width=1.5), marker=dict(size=[0, 13], color=T["cyan"], line=dict(color=T["surface"], width=2)))])
        fig.update_layout(xaxis=dict(title="Accounts reviewed, riskiest first", tickformat=".0%", range=[0, 1.01]),
                          yaxis=dict(title="Defaulters caught", tickformat=".0%", range=[0, 1.04]))
        chart(fig, "c_cap", "Share of defaulters caught against share of accounts reviewed", 390)
        insight(f"Reviewing the top <b>{share:.0%}</b> ({max(int(len(s) * share), 1):,} accounts) catches <b>{got:.0%}</b> of defaulters, "
                f"<b>{got / share:.1f}×</b> what random review would find.")


@st.fragment
def simulator_card():
    with card("sim"):
        header("What-if loss simulator",
               "Recalculates expected loss account by account under your assumptions. It is a scenario, not a forecast.")
        l, r = st.columns([1, 1.7], gap="large")
        with l:
            f_pd = st.slider("Default probability", 0.5, 2.0, step=0.05, key="sim_pd", format="%.2f×",
                             help="Multiplies every account's PD, capped at 100%.")
            f_exp = st.slider("Change in bills owed", -50, 100, step=5, key="sim_exp", format="%d%%") / 100
            f_lgd = st.slider("Share of the bill lost", 0.1, 1.0, step=0.05, key="sim_lgd")
            top = st.slider("Riskiest accounts contacted early", 0, 50, step=1, key="sim_top", format="%d%%") / 100
            eff = st.slider("Loss avoided on those accounts", 0, 100, step=5, key="sim_eff", format="%d%%",
                            help="Your assumption. The dataset has no record of how well outreach works.") / 100
        pd0, ex = s["PD"].to_numpy(), s["exposure"].to_numpy()
        pd1 = np.minimum(pd0 * f_pd, 1)
        k = int(len(s) * top)
        keep = np.where(np.arange(len(s)) < k, 1 - eff, 1.0)
        path = [el, (pd1 * ex).sum() * lgd, (pd1 * ex).sum() * (1 + f_exp) * lgd, (pd1 * ex).sum() * (1 + f_exp) * f_lgd,
                (pd1 * ex * keep).sum() * (1 + f_exp) * f_lgd]
        path = np.array(path) * NT_TO_USD
        diff = np.diff(path)
        with r:
            widgets.stats(key="sim_stats", data=dict(plain=True, cards=[
                dict(label="Current view", value=path[0], fmt="usd", desc=f"at {lgd:.0%} loss given default"),
                dict(label="Scenario", value=path[-1], fmt="usd", desc=f"{path[-1] / max(path[0], 1e-9) - 1:+.0%} against the current view"),
                dict(label="Saved by early contact", value=-diff[-1], fmt="usd", desc=f"across {k:,} accounts")]))
            fig = go.Figure(go.Waterfall(
                x=["Current", "Default<br>probability", "Bills<br>owed", "Loss<br>share", "Early<br>contact", "Scenario"],
                y=[path[0], *diff, path[-1]], measure=["absolute", *["relative"] * 4, "total"],
                increasing_marker_color=TIER_COLORS["High"], decreasing_marker_color=TIER_COLORS["Low"], totals_marker_color=T["blue"],
                connector_line=dict(color=T["line2"], width=1), cliponaxis=False, textposition="outside",
                text=[money(path[0] / NT_TO_USD), *[("+" if v >= 0 else "−") + money(abs(v) / NT_TO_USD) for v in diff], money(path[-1] / NT_TO_USD)],
                hovertemplate="%{text}<extra></extra>"))
            fig.update_layout(yaxis_tickprefix="$", yaxis_tickformat=".2s", showlegend=False, margin_t=26)
            chart(fig, "c_sim", "Waterfall from current expected loss to scenario loss", 320)


def page_tiers():
    page_head("Four tiers, ranked by predicted risk",
              "Tiers are cut by rank across all 30,000 accounts: the lowest half is Low, the next 30% Medium, the next 15% High and the top 5% Critical.")
    widgets.stats(key="tier_cards", data=dict(cards=[
        dict(label=r.risk_tier, color=TIER_COLORS[r.risk_tier], value=float(r.rate), fmt="pct0",
             desc=f"actually defaulted. {r.customers:,} accounts, {money(r.el)} expected loss, {r.el_share:.0%} of the total.",
             meters=[dict(label="Model PD", value=float(r.avg_PD), color=T["cyan"]),
                     dict(label="Defaulted", value=float(r.rate), color=TIER_COLORS[r.risk_tier])])
        for r in present.itertuples()]))
    capacity_card()
    simulator_card()


# ---------------------------------------------------------------- watch list
def open_in_scorer():
    cid = ss.wl_table.score
    if not cid:
        return
    row = load_statements().iloc[int(cid) - 1]
    apply_history(row[DELAY].to_numpy(), row[BILL].to_numpy(), row[PAY_AMT].to_numpy())
    ss.update(sc_limit=int(row.LIMIT_BAL), sc_age=int(row.AGE), sc_sex=int(row.SEX), sc_edu=int(row.EDUCATION),
              sc_mar=int(row.MARRIAGE), sc_loaded=int(cid), sc_preset=None, page="score")
    st.query_params["page"] = "score"


def page_watch():
    page_head("Accounts with the largest expected loss",
              "Sorted by expected loss, so a large bill with a moderate PD can outrank a small bill that is almost certain "
              "to default. Open a row for the full profile.")
    a, b = st.columns([3, 1], vertical_alignment="bottom", gap="large")
    n = a.slider("Accounts to show", 10, 500, key="wl_n")
    b.download_button("Download all matches", filtered_csv, "portfolio_filtered.csv", "text/csv", key="wl_csv",
                      on_click="ignore", width="stretch")
    top = view.sort_values("EL_adj", ascending=False).head(n)
    ranks = np.searchsorted(np.sort(pf["PD"].to_numpy()), top["PD"].to_numpy()) / len(pf)
    rows = [dict(id=int(r.customer_id), tier=r.risk_tier, tierRank=TIER_ORDER.index(r.risk_tier), pd=r.PD,
                 el=r.EL_adj * NT_TO_USD, bill=r.exposure * NT_TO_USD, limit=r.LIMIT_BAL * NT_TO_USD, late=int(r.PAY_1),
                 late6=int(r.TOTAL_DELAY), util=r.AVG_UTILIZATION, **{"def": int(r.DEFAULT)}, age=int(r.AGE), ageGroup=r.age_group,
                 band=r.credit_band, edu=EDU[r.EDUCATION], mar=MAR[r.MARRIAGE], pctile=float(k), p2b=r.PAY_TO_BILL,
                 elShare=r.EL_adj / max(el, 1e-9), status=REPAY.get(int(r.PAY_1), f"{int(r.PAY_1)} months late"))
            for r, k in zip(top.itertuples(), ranks)]
    widgets.table(key="wl_table", data=dict(rows=rows, colors=TIER_COLORS), on_score_change=open_in_scorer)
    insight(f"These {len(top):,} accounts are <b>{len(top) / len(view):.1%}</b> of the selection and hold "
            f"<b>{top['EL_adj'].sum() / max(el, 1e-9):.1%}</b> of its expected loss.")


# ---------------------------------------------------------------- scorer
def page_score():
    slot = st.empty()
    if "model_ready" not in ss:
        slot.html('<div class="skg" style="grid-template-columns:1.2fr 1fr"><div class="sk" style="height:520px"></div>'
                  '<div class="sk" style="height:520px"></div></div>')
    model, explainer = load_model()
    ss.model_ready = True
    slot.empty()
    page_head("Score a customer",
              "Change anything and the score updates at once. Months late: −2 no balance, −1 paid in full, 0 paying the "
              "minimum, 1 to 8 months behind. Inputs are in New Taiwan dollars, as in the source data.")
    l, r = st.columns([1.2, 1], gap="medium")
    with l, card("inputs"):
        header(f"Account {ss.sc_loaded:,} from the watch list" if ss.sc_loaded else "Customer profile",
               "Loaded with its real statements. Edit any figure to test a change." if ss.sc_loaded else "Start from an example, then adjust.")
        st.pills("Start from an example", list(PRESETS), key="sc_preset", on_change=apply_preset, label_visibility="collapsed")
        a, b, c = st.columns([1.4, 1, 1.1])
        limit = a.number_input("Credit limit (NT$)", 10_000, 1_000_000, step=10_000, key="sc_limit")
        age = b.number_input("Age", 21, 79, key="sc_age")
        sex = c.selectbox("Sex", list(SEX), format_func=SEX.get, key="sc_sex")
        a, b = st.columns(2)
        edu = a.selectbox("Education", list(EDU), format_func=EDU.get, key="sc_edu")
        mar = b.selectbox("Marital status", list(MAR), format_func=MAR.get, key="sc_mar")
        with st.container(key="hist_grid"):
            w = [1.1, .9, 1.3, 1.3]
            for col, name in zip(st.columns(w), ["Statement", "Months late", "Bill (NT$)", "Paid (NT$)"]):
                col.html(f'<div class="mhead">{name}</div>')
            late, bill, paid = [], [], []
            for i, month in enumerate(MONTHS):
                c0, c1, c2, c3 = st.columns(w)
                c0.html(f'<div class="mlabel">{month}</div>')
                late.append(c1.number_input(f"{month}, months late", -2, 8, step=1, key=f"sc_l{i}", label_visibility="collapsed"))
                bill.append(c2.number_input(f"{month}, bill", step=1_000, key=f"sc_b{i}", label_visibility="collapsed"))
                paid.append(c3.number_input(f"{month}, paid", min_value=0, step=500, key=f"sc_p{i}", label_visibility="collapsed"))

    row = {"LIMIT_BAL": limit, "SEX": sex, "EDUCATION": edu, "MARRIAGE": mar, "AGE": age}
    for i in range(6):
        row[DELAY[i]], row[BILL[i]], row[PAY_AMT[i]] = int(late[i]), float(bill[i]), float(paid[i])
    X = engineer(pd.DataFrame([row]))[FEATURES]
    p = float(model.predict_proba(X)[0, 1])
    tier = tier_for(p)
    exposure = max(row["BILL_AMT1"], 0)
    cuts = [0, *TIER_CUTS.iloc[1:].tolist(), 1]
    with r, card("result"):
        widgets.gauge(key="gauge", data=dict(
            p=p, tier=tier, color=TIER_COLORS[tier], verdict=VERDICT[tier], rank=float((pf["PD"] < p).mean()),
            el=p * exposure * lgd * NT_TO_USD, bill=exposure * NT_TO_USD,
            zones=[dict(name=n, color=TIER_COLORS[n], **{"from": cuts[i], "to": cuts[i + 1]}) for i, n in enumerate(TIER_ORDER)]))
        # re-score the same customer with one thing changed
        tests = []
        if max(late) > 0:
            tests.append(("With no late months", {**row, **{d: min(row[d], 0) for d in DELAY}}))
        if max(bill) > 0:
            tests.append(("With every bill halved", {**row, **{b: row[b] / 2 for b in BILL}}))
        tests.append(("With one more month late now", {**row, "PAY_1": min(max(row["PAY_1"], 0) + 1, 8)}))
        alt = model.predict_proba(engineer(pd.DataFrame([v for _, v in tests]))[FEATURES])[:, 1]
        header("If one thing were different", "The model re-scored with that change. It shows sensitivity, not cause.")
        st.html('<ul class="why">' + "".join(
            f"<li><span>{name}</span><b>{q:.1%} ({(q - p) * 100:+.1f} pts)</b></li>" for (name, _), q in zip(tests, alt)) + "</ul>")

    sv = np.asarray(explainer.shap_values(X))[0]
    contrib = (pd.DataFrame({"feature": FEATURES, "value": X.iloc[0].values, "shap": sv})
               .assign(abs=lambda d: d["shap"].abs()).sort_values("abs", ascending=False).head(8)[::-1])
    coded = {"SEX": SEX, "EDUCATION": EDU, "MARRIAGE": MAR}
    contrib["label"] = [f"{FEATURE_NAMES.get(f, f)}  ({coded[f][int(v)]})" if f in coded else
                        f"{FEATURE_NAMES.get(f, f)}  ({v:,.2f})".replace(".00)", ")")
                        for f, v in zip(contrib["feature"], contrib["value"])]
    with card("h_shap"):
        header("What moved the score", "The eight inputs with the most influence on this customer. Red pushes the score up, green pulls it down.")
        fig = go.Figure(go.Bar(x=contrib["shap"], y=contrib["label"], orientation="h",
                               marker_color=np.where(contrib["shap"] > 0, TIER_COLORS["Critical"], TIER_COLORS["Low"]),
                               text=contrib["shap"].map("{:+.2f}".format), textposition="outside", cliponaxis=False,
                               hovertemplate="<b>%{y}</b><br>%{x:+.3f} log-odds<extra></extra>"))
        fig.add_vline(x=0, line=dict(color=T["line2"], width=1))
        fig.update_layout(margin_t=8, xaxis_title="Contribution to the score (log-odds)", yaxis_showgrid=False, margin_r=48, margin_l=48)
        chart(fig, "c_shap", "Contribution of each input to this customer's score", 380)
        up, down = contrib[contrib["shap"] > 0], contrib[contrib["shap"] < 0]
        parts = []
        if len(up):
            parts.append(f"Biggest push up: {FEATURE_NAMES[up.iloc[-1].feature].lower()} (<b>{up.iloc[-1].shap:+.2f}</b>).")
        if len(down):
            parts.append(f"Biggest pull down: {FEATURE_NAMES[down.iloc[-1].feature].lower()} (<b>{down.iloc[-1].shap:+.2f}</b>).")
        insight(" ".join(parts))


# ---------------------------------------------------------------- model
def page_model():
    best = metrics["best_params"]
    page_head("From statement history to a loss figure", "Every number on this page comes from the saved training run.")
    with card("steps"):
        st.html(f"""<ol class="steps"><li><strong>Clean</strong>30,000 accounts, undocumented codes folded into "other"</li>
          <li><strong>Engineer</strong>{len(FEATURES)} inputs, including months late, credit used and share repaid</li>
          <li><strong>Train</strong>{best["n_estimators"]} boosted trees of depth {best["max_depth"]}, defaulters weighted {metrics["scale_pos_weight"]:.1f}×</li>
          <li><strong>Rank</strong>Accounts sorted by PD, then cut at 50%, 80% and 95%</li>
          <li><strong>Price</strong>Expected loss is PD × current bill × share lost</li></ol>""")
    widgets.stats(key="model_stats", data=dict(cards=[
        dict(label="ROC-AUC", value=tuned["roc_auc"], fmt="f3", desc="on 6,000 held-out accounts"),
        dict(label="Gini", value=metrics["gini"], fmt="f3", desc="coefficient, equal to 2 × AUC − 1"),
        dict(label="Recall", value=tuned["recall"], fmt="pct0", desc="of actual defaulters flagged"),
        dict(label="Precision", value=tuned["precision"], fmt="pct0", desc="of flagged accounts went on to default")]))
    l, r = st.columns(2, gap="medium")
    names = {"LogisticRegression": "Logistic<br>regression", "RandomForest": "Random<br>forest",
             "XGBoost (untuned)": "XGBoost<br>default", "XGBoost (tuned)": "XGBoost<br>tuned"}
    with l, card("comp"):
        header("Four models tried, tuned XGBoost kept", "Click a legend item to focus on one measure.")
        fig = go.Figure()
        for metric, name, col in [("roc_auc", "ROC-AUC", T["blue"]), ("recall", "Recall", T["cyan"]), ("f1", "F1", T["violet"])]:
            fig.add_bar(x=comp["model"].map(names), y=comp[metric], name=name, marker_color=col, cliponaxis=False,
                        text=comp[metric].map("{:.2f}".format), textposition="outside", textfont_size=11,
                        hovertemplate="%{y:.3f} " + name + "<extra></extra>")
        fig.update_layout(barmode="group", yaxis_range=[0, 1], bargap=.24, bargroupgap=.1)
        chart(fig, "c_comp", "ROC-AUC, recall and F1 for four models", 380)
        c = comp.set_index("model")
        insight(f"Tuning lifted recall from <b>{c.recall['XGBoost (untuned)']:.0%}</b> to <b>{c.recall['XGBoost (tuned)']:.0%}</b>. "
                f"Random forest is more accurate overall (<b>{c.accuracy['RandomForest']:.0%}</b>) but misses more defaulters.")
    with r, card("h_imp"):
        header("What the model leans on most", "Average size of each input's effect across held-out accounts.")
        top = shap_imp.head(8)[::-1]
        fig = go.Figure(go.Bar(x=top["mean_abs_shap"], y=top["feature"].map(lambda f: FEATURE_NAMES.get(f, f)), orientation="h",
                               marker_color=T["blue"], text=top["mean_abs_shap"].map("{:.2f}".format), textposition="outside",
                               cliponaxis=False, hovertemplate="<b>%{y}</b><br>%{x:.3f} log-odds on average<extra></extra>"))
        fig.update_layout(xaxis_title="Average impact on the score (log-odds)", yaxis_showgrid=False, margin_r=40)
        chart(fig, "c_imp", "Average impact of the eight strongest inputs", 380)
        two = shap_imp.head(2)["mean_abs_shap"].sum() / shap_imp["mean_abs_shap"].sum()
        insight(f"The two lateness measures account for <b>{two:.0%}</b> of the total effect across all {len(shap_imp)} inputs.")
    st.html(f'<p class="note">Parameters were chosen by a 5-fold grid search on F1. Defaulters are weighted '
            f'{metrics["scale_pos_weight"]:.1f}× during training so the model does not ignore them, which pushes predicted PDs above '
            f'the observed default rate.</p>')
    with st.expander("Charts from the analysis pipeline"):
        cols = st.columns(2)
        for i, f in enumerate(f for f in sorted(os.listdir(REPORTS)) if f.endswith(".png")):
            cols[i % 2].image(os.path.join(REPORTS, f), caption=f.replace("_", " ").removesuffix(".png"))


with st.container(key=f"page_{ss.page}"):
    {"portfolio": page_portfolio, "tiers": page_tiers, "watch": page_watch, "score": page_score, "model": page_model}[ss.page]()
warm_up()
