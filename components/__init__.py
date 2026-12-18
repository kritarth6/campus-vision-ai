"""UI components and shared enterprise SaaS styling for Campus Vision AI."""

import html
import streamlit as st


def inject_enterprise_css() -> None:
    """Inject clean white/navy/blue enterprise SaaS styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
            color: #0F172A;
        }
        /* Ensure native Streamlit labels, captions, and controls stay dark and legible on light panels */
        .stApp,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        div[role="radiogroup"] label p,
        [data-testid="stCheckbox"] label p,
        [data-testid="stMarkdownContainer"] > p,
        [data-testid="stMarkdownContainer"] > ul li,
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] h4 {
            color: #0F172A !important;
        }
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {
            color: #334155 !important;
        }
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        input, textarea {
            color: #0F172A !important;
            background-color: #FFFFFF !important;
        }
        button[kind="primary"],
        button[kind="primary"] p,
        button[kind="primary"] span {
            color: #FFFFFF !important;
        }
        button[kind="secondary"],
        button[kind="secondary"] p,
        button[kind="secondary"] span {
            color: #0F172A !important;
        }
        .cv-header {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 16px 22px;
            margin-bottom: 16px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
        }
        .cv-brand-title {
            font-size: 1.45rem;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.02em;
            margin: 0;
        }
        .cv-brand-sub {
            font-size: 0.88rem;
            color: #334155;
            margin: 2px 0 0 0;
        }
        .cv-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            height: 100%;
        }
        .cv-kpi-label {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #334155;
            margin-bottom: 6px;
        }
        .cv-kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
        }
        .cv-kpi-sub {
            font-size: 0.76rem;
            font-weight: 500;
            color: #334155;
            margin-top: 4px;
        }
        .cv-panel {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            margin-bottom: 14px;
        }
        .cv-panel-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 10px;
            padding-bottom: 8px;
            border-bottom: 1px solid #F1F5F9;
        }
        .cv-badge {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.03em;
        }
        .cv-badge-blue { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
        .cv-badge-green { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
        .cv-badge-red { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
        .cv-badge-amber { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
        .cv-badge-slate { background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }
        .cv-metric-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 6px 0;
            border-bottom: 1px dashed #F1F5F9;
            font-size: 0.88rem;
        }
        .cv-metric-row:last-child { border-bottom: none; }
        .cv-metric-key { color: #1E293B; font-weight: 600; }
        .cv-metric-val { color: #0F172A; font-weight: 700; }
        .cv-alert-box {
            border-radius: 10px;
            padding: 10px 14px;
            font-size: 0.86rem;
            font-weight: 600;
            margin-bottom: 10px;
        }
        .cv-alert-green { background: #ECFDF5; color: #065F46; border: 1px solid #6EE7B7; }
        .cv-alert-red { background: #FEF2F2; color: #991B1B; border: 1px solid #FCA5A5; }
        .cv-alert-amber { background: #FFFBEB; color: #92400E; border: 1px solid #FCD34D; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "", accent_color: str = "#0F172A") -> None:
    """Render a clean KPI card."""
    safe_label = html.escape(str(label))
    safe_val = html.escape(str(value))
    safe_sub = html.escape(str(subtitle))
    sub_html = f'<div class="cv-kpi-sub">{safe_sub}</div>' if safe_sub else ""
    st.markdown(
        f"""
        <div class="cv-kpi-card">
            <div class="cv-kpi-label">{safe_label}</div>
            <div class="cv-kpi-value" style="color: {accent_color};">{safe_val}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(text: str, variant: str = "slate") -> str:
    """Return an HTML status pill badge."""
    safe = html.escape(str(text))
    return f'<span class="cv-badge cv-badge-{variant}">{safe}</span>'

