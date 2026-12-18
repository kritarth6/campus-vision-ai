"""Live video feed, room intelligence, and camera health panels."""

import html
import pandas as pd
import streamlit as st

from components import status_badge_html


def render_live_video_panel(snap: dict) -> None:
    """Render the main live annotated video preview and active crossing banners."""
    indicators = snap["crossing_indicators"]
    st.markdown('<div class="cv-panel">', unsafe_allow_html=True)
    st.markdown('<div class="cv-panel-title">Live CCTV Analytics Stream</div>', unsafe_allow_html=True)

    # Real-time crossing indicator banners
    if indicators.get("entry_active") and indicators.get("exit_active"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                '<div class="cv-alert-box cv-alert-green">ENTRY DETECTED</div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                '<div class="cv-alert-box cv-alert-red">EXIT DETECTED</div>',
                unsafe_allow_html=True,
            )
    elif indicators.get("entry_active"):
        st.markdown(
            '<div class="cv-alert-box cv-alert-green">ENTRY DETECTED — Person crossed inward</div>',
            unsafe_allow_html=True,
        )
    elif indicators.get("exit_active"):
        st.markdown(
            '<div class="cv-alert-box cv-alert-red">EXIT DETECTED — Person crossed outward</div>',
            unsafe_allow_html=True,
        )

    if snap["camera_error"] and snap["camera_status"] in ("Error", "Disconnected", "Reconnecting..."):
        st.warning(snap["camera_error"])

    frame_rgb = snap["frame_rgb"]
    if frame_rgb is not None:
        st.image(frame_rgb, channels="RGB", use_container_width=True)
    else:
        st.markdown(
            """
            <div style="
                background: #F1F5F9;
                border: 2px dashed #CBD5E1;
                border-radius: 10px;
                padding: 80px 24px;
                text-align: center;
                color: #1E293B;
            ">
                <div style="font-size: 1.05rem; font-weight: 700; color: #0F172A; margin-bottom: 6px;">
                    No Active Video Stream
                </div>
                <div style="font-size: 0.88rem; color: #334155;">
                    Select Webcam, Upload Video, or RTSP Stream in the sidebar and click <strong>Start</strong>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def render_room_intelligence_panel(snap: dict) -> None:
    """Render Room Occupancy, posture breakdown, discrepancy warning, and lighting alert."""
    analytics = snap["analytics"]
    postures = analytics.posture_counts
    lighting = snap["lighting"]
    discrepancy_active, discrepancy_msg = snap["discrepancy_warning"]

    room_badge = (
        status_badge_html("ROOM OCCUPIED", "green")
        if analytics.room_status == "ROOM OCCUPIED"
        else status_badge_html("ROOM EMPTY", "slate")
    )

    st.markdown('<div class="cv-panel">', unsafe_allow_html=True)
    st.markdown(
        f'<div class="cv-panel-title" style="display:flex;justify-content:space-between;align-items:center;">'
        f'<span>Room Intelligence</span>{room_badge}</div>',
        unsafe_allow_html=True,
    )

    if lighting.lights_on_empty_alert:
        st.markdown(
            '<div class="cv-alert-box cv-alert-amber">'
            f'LIGHTS ON – ROOM EMPTY (ROI brightness {lighting.avg_brightness:.1f}; '
            f'daylight/ambient light can affect estimate)'
            "</div>",
            unsafe_allow_html=True,
        )

    if discrepancy_active:
        st.markdown(
            f'<div class="cv-alert-box cv-alert-amber">{html.escape(discrepancy_msg)}</div>',
            unsafe_allow_html=True,
        )

    seated_count = postures.get("Seated", 0)
    standing_moving_count = postures.get("Standing", 0) + postures.get("Moving", 0)
    rows = [
        ("Estimated Occupancy", str(analytics.currently_present)),
        ("Currently Visible People", str(analytics.currently_visible)),
        ("Total People Detected (Tracks)", str(analytics.total_people_detected)),
        ("Posture Summary", f"Seated: {seated_count}, Standing/Moving: {standing_moving_count}"),
        ("Seated People", str(seated_count)),
        ("Standing People", str(postures.get("Standing", 0))),
        ("Moving People", str(postures.get("Moving", 0))),
        ("Unknown Posture", str(postures.get("Unknown", 0))),
    ]
    if lighting.enabled:
        lit_label = f"Lit ({lighting.avg_brightness:.1f})" if lighting.is_lit else f"Dim ({lighting.avg_brightness:.1f})"
        rows.append(("Room Lighting (ROI Estimate)", lit_label))

    html_rows = "".join(
        f'<div class="cv-metric-row"><span class="cv-metric-key">{html.escape(k)}</span>'
        f'<span class="cv-metric-val">{html.escape(v)}</span></div>'
        for k, v in rows
    )
    st.markdown(html_rows, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


def render_camera_health_panel(snap: dict) -> None:
    """Render blur/sharpness, motion status, FPS, latency, and connection health."""
    quality = snap["quality"]
    motion = snap["motion"]

    if quality.status == "CLEAR":
        q_badge = status_badge_html("CLEAR", "green")
    elif quality.status == "SLIGHTLY BLURRY":
        q_badge = status_badge_html("SLIGHTLY BLURRY", "amber")
    else:
        q_badge = status_badge_html("BLURRY - FLAG FOR REVIEW", "red")

    st.markdown('<div class="cv-panel">', unsafe_allow_html=True)
    st.markdown(
        f'<div class="cv-panel-title" style="display:flex;justify-content:space-between;align-items:center;">'
        f'<span>Camera Health</span>{q_badge}</div>',
        unsafe_allow_html=True,
    )

    if quality.is_blurry:
        st.markdown(
            f'<div class="cv-alert-box cv-alert-red">{html.escape(quality.reliability_note)}</div>',
            unsafe_allow_html=True,
        )

    rows = [
        ("Connection Status", snap["camera_status"]),
        ("Blur Score (Laplacian)", f"{quality.blur_score:.1f}"),
        ("Quality Warning Count", str(quality.quality_warning_count)),
        ("Motion Status", f"{motion.status_label} ({motion.motion_percentage:.2f}%)"),
        ("Processing FPS", f"{snap['fps']:.1f}"),
        ("Inference Latency", f"{snap['inference_latency_ms']:.1f} ms"),
        ("Compute / Memory", f"{snap['device']} | {snap['memory_mb']:.0f} MB"),
    ]
    html_rows = "".join(
        f'<div class="cv-metric-row"><span class="cv-metric-key">{html.escape(k)}</span>'
        f'<span class="cv-metric-val">{html.escape(v)}</span></div>'
        for k, v in rows
    )
    st.markdown(html_rows, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


def render_live_monitoring_page(snap: dict) -> None:
    """Full Live Monitoring view with video panel, room intelligence, and active tracks."""
    col_left, col_right = st.columns([2.2, 1.0], gap="medium")
    with col_left:
        render_live_video_panel(snap)
    with col_right:
        render_room_intelligence_panel(snap)
        render_camera_health_panel(snap)

    st.markdown('<div class="cv-panel">', unsafe_allow_html=True)
    st.markdown('<div class="cv-panel-title">Active Tracked People (Current Frame)</div>', unsafe_allow_html=True)
    tracks = snap["tracked_people"]
    if tracks:
        df = pd.DataFrame(
            [
                {
                    "Tracking ID": f"#{t['track_id']}",
                    "Confidence": f"{t['conf']:.2f}",
                    "Posture": t.get("posture", "Unknown"),
                    "Status": t.get("status", "active"),
                    "BBox (x1, y1, x2, y2)": f"({int(t['bbox'][0])}, {int(t['bbox'][1])}, {int(t['bbox'][2])}, {int(t['bbox'][3])})",
                }
                for t in tracks
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No tracked people currently visible in the frame.")
    st.markdown("</div>", unsafe_allow_html=True)

