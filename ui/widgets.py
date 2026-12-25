"""Custom front-end widgets, mounted with Streamlit's v2 component API (no iframes, no build step)."""
from pathlib import Path

import streamlit as st

DIR = Path(__file__).parent / "components"


def _read(name):
    return (DIR / name).read_text(encoding="utf-8")


def _register(name):
    return st.components.v2.component(
        f"ledger_{name}", html='<div class="root"></div>',
        css=_read("shared.css") + _read(f"{name}.css"), js=_read("shared.js") + _read(f"{name}.js"))


# SVG <defs> must live in the page itself, not a shadow root, for the chart CSS to reach them
defs = st.components.v2.component(
    "ledger_defs", html='<div class="ledger-defs"></div>', isolate_styles=False,
    js="export default ({data, parentElement}) => { parentElement.querySelector('.ledger-defs').innerHTML = data; }")
nav, hero, kpis, stats, table, gauge = (_register(n) for n in ("nav", "hero", "kpis", "stats", "table", "gauge"))
