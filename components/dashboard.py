"""Main executive dashboard layout for Campus Vision AI."""

import streamlit as st

from components import render_kpi_card
from components.analytics import render_analytics_charts
from components.event_log import render_event_log_panel
from components.live_monitor import (
    render_camera_health_panel,
    render_live_video_panel,
    render_room_intelligence_panel,
)


def render_kpi_row(snap: dict) -> None:
    """Render the 6 primary enterprise KPI cards."""
    analytics = snap["analytics"]
    cam_status = snap["camera_status"]

    status_color = "#047857" if cam_status == "Connected" else (
        "#B91C1C" if cam_status in ("Error", "Disconnected") else "#B45309"
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6, gap="small")
    with k1:
        render_kpi_card(
            "Currently Present",
            str(analytics.currently_present),
            f"Visible now: {analytics.currently_visible}",
            accent_color="#2563EB",
        )
    with k2:
        render_kpi_card(
            "Total Entries",
            str(analytics.total_entries),
            "Doorway inward crossings",
            accent_color="#047857",
        )
    with k3:
        render_kpi_card(
            "Total Exits",
            str(analytics.total_exits),
            "Doorway outward crossings",
            accent_color="#B91C1C",
        )
    with k4:
        render_kpi_card(
            "Unique Entry Events",
            str(analytics.unique_entry_events),
            "Unique session track IDs",
            accent_color="#0F172A",
        )
    with k5:
        render_kpi_card(
            "Processing FPS",
            f"{snap['fps']:.1f}",
            f"Latency: {snap['inference_latency_ms']:.0f} ms",
            accent_color="#1D4ED8",
        )
    with k6:
        render_kpi_card(
            "Camera Status",
            cam_status,
            snap["source_type"],
            accent_color=status_color,
        )


def render_dashboard_page(snap: dict) -> None:
    """Render the unified Campus Vision AI monitoring dashboard."""
    render_kpi_row(snap)
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    col_video, col_side = st.columns([1.85, 1.0], gap="medium")
    with col_video:
        render_live_video_panel(snap)
    with col_side:
        render_room_intelligence_panel(snap)
        render_camera_health_panel(snap)

    render_analytics_charts(snap, compact=True)
    render_event_log_panel(snap, max_rows=15)

