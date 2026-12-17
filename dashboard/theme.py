"""EnergySense AI visual theme."""
from __future__ import annotations

from functools import lru_cache
from html import escape
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

_CSS_PATH = Path(__file__).with_name("styles.css")

# ---- Palette (keep in sync with styles.css) ----
INK = "#12303B"
SURFACE = "#F8F9F6"
GRID = "#DDE2DC"
AMBER = "#E59500"   # consumption / load
TEAL = "#0F766E"    # savings, healthy, forecasts
RED = "#C8402B"     # anomalies
SLATE = "#5B7C99"
OLIVE = "#8A9A3B"
PLUM = "#7A4E7E"

COLORWAY = [AMBER, TEAL, INK, RED, SLATE, OLIVE, PLUM]
SEQUENTIAL = [[0.0, "#F6EFD6"], [0.35, "#F2C14E"], [0.7, AMBER], [1.0, "#7A3F00"]]

SEVERITY_COLORS = {"low": TEAL, "medium": AMBER, "high": RED, "critical": "#7A1F2B"}
PRIORITY_COLORS = {"low": SLATE, "medium": AMBER, "high": RED}

DISPLAY_FONT = "Bricolage Grotesque, Segoe UI, sans-serif"
BODY_FONT = "Instrument Sans, Segoe UI, sans-serif"


def semantic_color(label: str, mapping: dict[str, str], default: str = SLATE) -> str:
    """Case-insensitive lookup, e.g. semantic_color("High", SEVERITY_COLORS)."""
    return mapping.get(str(label).strip().lower(), default)


def _build_template() -> go.layout.Template:
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family=BODY_FONT, color=INK, size=13),
        colorway=COLORWAY,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=SURFACE,
        margin=dict(l=52, r=24, t=64, b=48),
        title=dict(font=dict(family=DISPLAY_FONT, size=17, color=INK), x=0, xanchor="left"),
        xaxis=dict(
            showgrid=False, zeroline=False, linecolor=INK,
            ticks="outside", tickcolor=INK, ticklen=5,
        ),
        yaxis=dict(
            gridcolor=GRID, zeroline=False, ticks="",
            linecolor="rgba(0,0,0,0)",
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1, bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(bgcolor=INK, font=dict(family=BODY_FONT, color="#FFFFFF")),
        colorscale=dict(sequential=SEQUENTIAL),
    )
    t.data.scatter = [go.Scatter(line=dict(width=2.2))]
    t.data.bar = [go.Bar(marker=dict(line=dict(width=0)))]
    return t


def _register_plotly_template() -> None:
    pio.templates["energysense"] = _build_template()
    pio.templates.default = "energysense"


@lru_cache(maxsize=1)
def _load_css() -> str:
    return _CSS_PATH.read_text(encoding="utf-8")


def apply_theme(page_title: str = "EnergySense AI", page_icon: str = "⚡") -> None:
    """Call once, first thing in app.py (it runs st.set_page_config)."""
    st.set_page_config(
        page_title=page_title,
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(f"<style>{_load_css()}</style>", unsafe_allow_html=True)
    _register_plotly_template()


def sidebar_brand(name: str = "EnergySense") -> None:
    st.markdown(
        f'<div class="es-brand"><span class="es-brand__lamp"></span>{escape(name)}</div>',
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str = "", meta: str = "") -> None:
    sub = f"<p>{escape(subtitle)}</p>" if subtitle else ""
    right = f'<div class="es-header__meta">{escape(meta)}</div>' if meta else ""
    st.markdown(
        f'<header class="es-header"><div><h1>{escape(title)}</h1>{sub}</div>{right}</header>',
        unsafe_allow_html=True,
    )


def section_title(title: str, note: str = "") -> None:
    right = f"<span>{escape(note)}</span>" if note else ""
    st.markdown(
        f'<div class="es-section"><h3>{escape(title)}</h3>{right}</div>',
        unsafe_allow_html=True,
    )


def info_banner(text: str, tone: str = "info") -> None:
    """tone: "info" (amber tint), "warn" (red tint) or "ok" (teal tint)."""
    cls = {"warn": " es-note--warn", "ok": " es-note--ok"}.get(tone, "")
    st.markdown(f'<div class="es-note{cls}">{escape(text)}</div>', unsafe_allow_html=True)
