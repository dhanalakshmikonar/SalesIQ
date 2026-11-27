"""Shared enterprise SaaS CSS styling and UI helpers for SalesIQ."""

from __future__ import annotations

from datetime import date, datetime

import streamlit as st

NAVY_PRIMARY = "#1B365D"
NAVY_DARK = "#10243E"
SLATE_ACCENT = "#2B547E"
TEAL_ACCENT = "#0D9488"
BG_LIGHT = "#F5F7FA"
BORDER_GREY = "#E2E8F0"
TEXT_PRIMARY = "#1E293B"
TEXT_MUTED = "#64748B"


def inject_custom_css() -> None:
    """Inject modern Navy/White/Light-Grey SaaS styles."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {BG_LIGHT};
            color: {TEXT_PRIMARY};
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: {NAVY_DARK};
            border-right: 1px solid #1E3A5F;
        }}
        section[data-testid="stSidebar"] * {{
            color: #F8FAFC;
        }}
        section[data-testid="stSidebar"] .stSelectbox label,
        section[data-testid="stSidebar"] .stRadio label {{
            color: #CBD5E1 !important;
            font-size: 0.85rem;
            font-weight: 600;
        }}
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
            background-color: #17304F !important;
            border-color: #2B4C73 !important;
            color: #FFFFFF !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            padding: 0.45rem 0.7rem;
            border-radius: 8px;
            margin-bottom: 2px;
            transition: background-color 0.15s ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background-color: rgba(255, 255, 255, 0.08);
        }}

        /* Page header banner */
        .salesiq-header {{
            background: linear-gradient(135deg, {NAVY_PRIMARY} 0%, {SLATE_ACCENT} 100%);
            color: #FFFFFF;
            padding: 1.35rem 1.75rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 14px rgba(16, 36, 62, 0.12);
        }}
        .salesiq-header h1 {{
            margin: 0;
            font-size: 1.6rem;
            font-weight: 700;
            color: #FFFFFF;
            letter-spacing: -0.02em;
        }}
        .salesiq-header p {{
            margin: 0.35rem 0 0 0;
            font-size: 0.92rem;
            color: #E2E8F0;
        }}

        /* KPI cards */
        .kpi-card {{
            background-color: #FFFFFF;
            border: 1px solid {BORDER_GREY};
            border-top: 3px solid {NAVY_PRIMARY};
            border-radius: 10px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
            height: 100%;
        }}
        .kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {TEXT_MUTED};
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {NAVY_PRIMARY};
            line-height: 1.2;
            word-break: break-word;
        }}
        .kpi-sub {{
            font-size: 0.8rem;
            margin-top: 0.35rem;
            color: {TEXT_MUTED};
        }}
        .kpi-pos {{ color: #059669; font-weight: 600; }}
        .kpi-neg {{ color: #DC2626; font-weight: 600; }}

        /* Section cards */
        .panel-card {{
            background-color: #FFFFFF;
            border: 1px solid {BORDER_GREY};
            border-radius: 10px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
        }}
        .insight-card {{
            background-color: #FFFFFF;
            border: 1px solid {BORDER_GREY};
            border-left: 4px solid {NAVY_PRIMARY};
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.75rem;
        }}
        .insight-positive {{ border-left-color: #059669; }}
        .insight-warning {{ border-left-color: #D97706; }}
        .insight-info {{ border-left-color: #2563EB; }}

        .brand-box {{
            padding: 0.4rem 0 0.8rem 0;
            border-bottom: 1px solid rgba(255,255,255,0.12);
            margin-bottom: 0.9rem;
        }}
        .brand-title {{
            font-size: 1.45rem;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: -0.02em;
            margin: 0;
        }}
        .brand-tagline {{
            font-size: 0.78rem;
            color: #93C5FD;
            margin-top: 0.15rem;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent enterprise page banner."""
    st.markdown(
        f"""
        <div class="salesiq-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    delta_tone: str = "neutral",
) -> None:
    """Render a styled KPI card."""
    tone_cls = ""
    if delta_tone == "positive":
        tone_cls = "kpi-pos"
    elif delta_tone == "negative":
        tone_cls = "kpi-neg"

    sub_html = f'<div class="kpi-sub {tone_cls}">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_currency(amount: float, symbol: str = "₹") -> str:
    """Format currency with Indian digit grouping."""
    integer_part, decimal_part = f"{abs(amount):.2f}".split(".")
    if len(integer_part) > 3:
        last_three = integer_part[-3:]
        remaining = integer_part[:-3]
        groups = []
        while remaining:
            groups.insert(0, remaining[-2:])
            remaining = remaining[:-2]
        integer_part = ",".join(groups + [last_three])
    sign = "-" if amount < 0 else ""
    return f"{sign}{symbol}{integer_part}.{decimal_part}"


def format_indian_date(value: str | date | datetime) -> str:
    """Format ISO date values for display in Indian day/month/year order."""
    if isinstance(value, (date, datetime)):
        return value.strftime("%d/%m/%Y")
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").strftime("%d/%m/%Y")
