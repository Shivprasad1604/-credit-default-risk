"""Design tokens, page CSS and the Plotly template for both colour modes."""
from pathlib import Path
from urllib.parse import quote

import plotly.graph_objects as go

HERE = Path(__file__).parent
SANS = "'Plus Jakarta Sans', Inter, system-ui, sans-serif"
MONO = "'JetBrains Mono', ui-monospace, monospace"
TIER_ORDER = ["Low", "Medium", "High", "Critical"]

# Risk colours are reserved for severity; blue / cyan / violet carry everything else.
# Each set was checked for colour-blind separation against its own surface.
TOKENS = {
    "dark": dict(
        bg="#080F1E", surface="#0D1628", raised="#132038", text="#E8EEF9", muted="#9FB0CC", faint="#7587A6",
        line="rgba(148,175,220,.14)", line2="rgba(148,175,220,.28)", grid="rgba(148,175,220,.10)",
        glass="rgba(10,18,35,.74)", card="linear-gradient(160deg, rgba(24,38,66,.72), rgba(13,22,40,.78))",
        shadow="0 1px 0 rgba(255,255,255,.04) inset, 0 14px 34px -18px rgba(0,0,0,.7)",
        accent="#22C3DD", blue="#3D82F6", cyan="#22C3DD", violet="#9B7BF5",
        low="#12B886", medium="#F5CB45", high="#F0732A", critical="#D6294B",
        wash1="rgba(61,130,246,.20)", wash2="rgba(155,123,245,.13)", gridpage="rgba(148,175,220,.035)",
        heat="#BF5218", heat2="#2A62C4", track="none", grain=".05", onaccent="#04121A", scheme="dark"),
    "light": dict(
        bg="#F3F6FB", surface="#FFFFFF", raised="#EAF0F8", text="#0E1A30", muted="#4A5B78", faint="#64748F",
        line="rgba(22,45,90,.12)", line2="rgba(22,45,90,.26)", grid="rgba(22,45,90,.09)",
        glass="rgba(250,252,255,.82)", card="linear-gradient(160deg, #FFFFFF, #FBFCFE)",
        shadow="0 1px 2px rgba(16,35,75,.05), 0 14px 30px -20px rgba(16,35,75,.28)",
        accent="#0B7F96", blue="#2563EB", cyan="#0E9DB8", violet="#7C3AED",
        low="#0B8F63", medium="#E0A100", high="#D9480F", critical="#9F1239",
        wash1="rgba(37,99,235,.10)", wash2="rgba(124,58,237,.07)", gridpage="rgba(22,45,90,.035)",
        heat="#F0A27E", heat2="#94B5F8", track="brightness(.74)", grain=".025", onaccent="#FFFFFF", scheme="light"),
}

# Lucide icon paths (ISC licence), used as CSS masks on native Streamlit buttons
LUCIDE = {
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>',
    "moon": '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
    "download": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3"/>',
    "reset": '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8M3 3v5h5"/>',
}


def _mask(name):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="black" '
           f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{LUCIDE[name]}</svg>')
    return f"url(\"data:image/svg+xml,{quote(svg)}\")"


def _logo(color):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 34 34"><rect width="34" height="34" rx="10" fill="{color}"/>'
           '<g fill="none" stroke="#fff" stroke-linecap="round"><path d="M8 23.5c4 0 4.5-13 9-13s5 13 9 13" stroke-width="2.4"/>'
           '<path d="M8 23.5c4 0 5-6.5 9-6.5s5 6.5 9 6.5" stroke-opacity=".55" stroke-width="1.8"/></g></svg>')
    return f"url(\"data:image/svg+xml,{quote(svg)}\")"


def tier_colors(mode):
    return {t: TOKENS[mode][t.lower()] for t in TIER_ORDER}


def alpha(hex_color, a):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{a})"


def _rgb(hex_color):
    return "rgb({}, {}, {})".format(*(int(hex_color[i:i + 2], 16) for i in (1, 3, 5)))


GRADIENT_KEYS = ["blue", "cyan", "violet", "low", "medium", "high", "critical"]


def gradient_defs(mode):
    """SVG gradients that css() maps onto Plotly bars (Plotly has no gradient fill for bars)."""
    out = []
    for k in GRADIENT_KEYS:
        c = TOKENS[mode][k]
        stops = f'<stop offset="0" stop-color="{c}"/><stop offset="1" stop-color="{c}" stop-opacity=".5"/>'
        out.append(f'<linearGradient id="gv-{k}" x1="0" y1="0" x2="0" y2="1">{stops}</linearGradient>')
        out.append(f'<linearGradient id="gh-{k}" x1="1" y1="0" x2="0" y2="0">{stops}</linearGradient>')
    return ('<svg width="0" height="0" aria-hidden="true" style="position:absolute"><defs>'
            + "".join(out) + "</defs></svg>")


def css(mode):
    t = TOKENS[mode]
    root = ":root{" + "".join(f"--{k}:{v};" for k, v in t.items() if k != "scheme")
    root += f"--logo:{_logo(t['blue'])};"
    root += f"--sans:{SANS};--mono:{MONO};color-scheme:{t['scheme']};"
    root += f"--i-theme:{_mask('sun' if mode == 'dark' else 'moon')};--i-download:{_mask('download')};--i-reset:{_mask('reset')};}}"
    bars = "".join(
        f'.js-plotly-plot .bars path[style*="{_rgb(t[k])}"]{{fill:url(#gv-{k}) {t[k]}!important}}'
        f'[class*="st-key-card_h_"] .js-plotly-plot .bars path[style*="{_rgb(t[k])}"]{{fill:url(#gh-{k}) {t[k]}!important}}'
        for k in GRADIENT_KEYS)
    return f"<style>{root}{(HERE / 'styles.css').read_text(encoding='utf-8')}{bars}</style>"


def template(mode):
    t = TOKENS[mode]
    axis = dict(gridcolor=t["grid"], zeroline=False, linecolor=t["line2"], automargin=True,
                tickfont=dict(family=MONO, size=11, color=t["muted"]),
                title=dict(font=dict(size=12, color=t["muted"]), standoff=12))
    return go.layout.Template(layout=go.Layout(
        font=dict(family=SANS, color=t["text"], size=12.5),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[t["blue"], t["cyan"], t["violet"]],
        xaxis={**axis, "showgrid": False}, yaxis={**axis, "linecolor": "rgba(0,0,0,0)"},
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=t["muted"], size=12)),
        margin=dict(l=8, r=12, t=34, b=8), bargap=.38, barcornerradius=5,
        transition=dict(duration=350, easing="cubic-in-out"),
        hoverlabel=dict(bgcolor=t["raised"], bordercolor=t["line2"], align="left",
                        font=dict(family=SANS, size=12.5, color=t["text"])),
        modebar=dict(bgcolor="rgba(0,0,0,0)", color=t["faint"], activecolor=t["accent"])))
