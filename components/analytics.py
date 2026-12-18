"""Plotly analytics charts for Campus Vision AI using real session data."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


_PLOTLY_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FFFFFF",
    font=dict(color="#0F172A", family="Inter, sans-serif", size=12),
    margin=dict(l=28, r=18, t=38, b=28),
    height=290,
)


def render_analytics_charts(snap: dict, compact: bool = False) -> None:
    """Render Entry vs Exit, Occupancy Trend, Posture Distribution, and Activity over Time."""
    analytics = snap["analytics"]
    ts_data = analytics.timeseries

    if not ts_data and analytics.total_entries == 0 and analytics.total_exits == 0:
        st.info(
            "No analytics telemetry recorded yet. Start a video stream to collect real-time "
            "entry/exit, occupancy, motion, and posture metrics."
        )
        return

    df = pd.DataFrame(ts_data) if ts_data else pd.DataFrame()

    c1, c2 = st.columns(2, gap="medium")

    # 1. Entry vs Exit Chart
    with c1:
        st.markdown('<div class="cv-panel">', unsafe_allow_html=True)
        fig_ee = go.Figure(
            data=[
                go.Bar(
                    name="Entries",
                    x=["Total Entries", "Unique Entry Events", "Total Exits"],
                    y=[
                        analytics.total_entries,
                        analytics.unique_entry_events,
                        analytics.total_exits,
                    ],
                    marker_color=["#2563EB", "#0EA5E9", "#EF4444"],
                    text=[
                        analytics.total_entries,
                        analytics.unique_entry_events,
                        analytics.total_exits,
                    ],
                    textposition="auto",
                )
            ]
        )
        fig_ee.update_layout(
            title="Entry vs Exit Summary",
            yaxis_title="Count",
            showlegend=False,
            **_PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig_ee, use_container_width=True, key=f"ee_chart_{compact}")
        st.markdown("</div>", unsafe_allow_html=True)

    # 2. Occupancy Trend
    with c2:
        st.markdown('<div class="cv-panel">', unsafe_allow_html=True)
        fig_occ = go.Figure()
        if not df.empty:
            fig_occ.add_trace(
                go.Scatter(
                    x=df["time"],
                    y=df["occupancy"],
                    name="Estimated Present",
                    mode="lines+markers",
                    line=dict(color="#2563EB", width=2.5),
                    fill="tozeroy",
                    fillcolor="rgba(37, 99, 235, 0.10)",
                )
            )
            fig_occ.add_trace(
                go.Scatter(
                    x=df["time"],
                    y=df["visible"],
                    name="Visible Tracks",
                    mode="lines",
                    line=dict(color="#64748B", width=1.8, dash="dot"),
                )
            )
        fig_occ.update_layout(
            title="Occupancy Trend Over Time",
            xaxis_title="Time",
            yaxis_title="People",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            **_PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig_occ, use_container_width=True, key=f"occ_chart_{compact}")
        st.markdown("</div>", unsafe_allow_html=True)

    if compact:
        return

    c3, c4 = st.columns(2, gap="medium")

    # 3. Seated vs Standing Distribution
    with c3:
        st.markdown('<div class="cv-panel">', unsafe_allow_html=True)
        postures = analytics.posture_counts
        labels = ["Seated", "Standing", "Moving", "Unknown"]
        values = [postures.get(k, 0) for k in labels]
        if sum(values) == 0:
            st.markdown('<div class="cv-panel-title">Posture Distribution (Current Frame)</div>', unsafe_allow_html=True)
            st.caption("No active person detections in the current frame for posture breakdown.")
        else:
            fig_pos = go.Figure(
                data=[
                    go.Pie(
                        labels=labels,
                        values=values,
                        hole=0.45,
                        marker=dict(colors=["#2563EB", "#10B981", "#F59E0B", "#94A3B8"]),
                    )
                ]
            )
            fig_pos.update_layout(
                title="Seated / Standing / Moving Distribution",
                **_PLOTLY_LAYOUT,
            )
            st.plotly_chart(fig_pos, use_container_width=True, key="posture_pie_chart")
        st.markdown("</div>", unsafe_allow_html=True)

    # 4. Activity & Blur Quality Over Time
    with c4:
        st.markdown('<div class="cv-panel">', unsafe_allow_html=True)
        fig_act = go.Figure()
        if not df.empty:
            fig_act.add_trace(
                go.Scatter(
                    x=df["time"],
                    y=df["motion_pct"],
                    name="Motion (%)",
                    mode="lines",
                    line=dict(color="#1D4ED8", width=2.2),
                )
            )
            fig_act.add_trace(
                go.Scatter(
                    x=df["time"],
                    y=df["entries"],
                    name="Cumulative Entries",
                    mode="lines",
                    line=dict(color="#10B981", width=1.8),
                )
            )
            fig_act.add_trace(
                go.Scatter(
                    x=df["time"],
                    y=df["exits"],
                    name="Cumulative Exits",
                    mode="lines",
                    line=dict(color="#EF4444", width=1.8),
                )
            )
        fig_act.update_layout(
            title="Room Activity Over Time",
            xaxis_title="Time",
            yaxis_title="Value",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            **_PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig_act, use_container_width=True, key="activity_line_chart")
        st.markdown("</div>", unsafe_allow_html=True)

