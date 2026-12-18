"""Main Streamlit application entrypoint for Campus Vision AI."""

import streamlit as st

from components import inject_enterprise_css, status_badge_html
from components.analytics import render_analytics_charts
from components.dashboard import render_dashboard_page
from components.event_log import render_event_log_panel
from components.live_monitor import render_live_monitoring_page
from components.sidebar import render_sidebar
from config import AppConfig
from video_processor import VideoProcessor


st.set_page_config(
    page_title="Campus Vision AI | Smart Campus CCTV Analytics",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_processor() -> VideoProcessor:
    """Create and persist a single VideoProcessor instance per session."""
    if "video_processor" not in st.session_state:
        st.session_state["video_processor"] = VideoProcessor(AppConfig())
    return st.session_state["video_processor"]


def _render_header(snap: dict) -> None:
    """Render clean enterprise top bar."""
    cam_status = snap["camera_status"]
    badge_variant = (
        "green"
        if cam_status == "Connected"
        else ("red" if cam_status in ("Error", "Disconnected") else "amber")
    )
    room_variant = "green" if snap["analytics"].room_status == "ROOM OCCUPIED" else "slate"

    st.markdown(
        f"""
        <div class="cv-header">
            <div>
                <h1 class="cv-brand-title">CAMPUS VISION AI</h1>
                <p class="cv-brand-sub">Real-Time Intelligent Campus Monitoring</p>
            </div>
            <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
                {status_badge_html(f"Stream: {cam_status}", badge_variant)}
                {status_badge_html(snap["analytics"].room_status, room_variant)}
                {status_badge_html("In-Memory Session", "blue")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_settings_page(processor: VideoProcessor) -> None:
    """Render interactive pipeline, doorway line, quality, and alert settings."""
    cfg = processor.config
    st.markdown('<div class="cv-panel">', unsafe_allow_html=True)
    st.markdown('<div class="cv-panel-title">Pipeline & Analytics Configuration</div>', unsafe_allow_html=True)

    with st.form("campus_vision_settings_form"):
        c1, c2 = st.columns(2, gap="large")

        with c1:
            st.markdown("##### Detection & Performance")
            conf_thresh = st.slider(
                "YOLO Confidence Threshold",
                min_value=0.15,
                max_value=0.85,
                value=float(cfg.confidence_threshold),
                step=0.05,
            )
            target_fps = st.slider(
                "Target Processing FPS",
                min_value=2.0,
                max_value=15.0,
                value=float(cfg.target_fps),
                step=1.0,
            )
            pose_enabled = st.checkbox(
                "Enable Posture Classification (Seated / Standing / Moving)",
                value=bool(cfg.pose_enabled),
            )
            pose_every_n = st.slider(
                "Run Pose Model Every N Frames",
                min_value=1,
                max_value=5,
                value=int(cfg.pose_every_n_frames),
                step=1,
            )

            st.markdown("##### Motion & Frame Quality")
            motion_pct = st.slider(
                "Motion Alert Threshold (%)",
                min_value=0.2,
                max_value=10.0,
                value=float(cfg.motion_threshold_pct),
                step=0.2,
            )
            blur_clear = st.number_input(
                "Clear Frame Threshold (Laplacian Variance)",
                min_value=30.0,
                max_value=500.0,
                value=float(cfg.blur_clear_threshold),
                step=5.0,
            )
            blur_slight = st.number_input(
                "Slightly Blurry Threshold (Below = Blurry Flag)",
                min_value=5.0,
                max_value=250.0,
                value=float(cfg.blur_slightly_threshold),
                step=5.0,
            )

        with c2:
            st.markdown("##### Virtual Doorway Line (Entry / Exit)")
            st.caption(
                "Normalized coordinates (0.0 to 1.0). Ensure the camera shows a reasonably "
                "visible doorway for reliable crossing detection."
            )
            preset = st.selectbox(
                "Doorway Line Preset",
                options=[
                    "Keep Current Coordinates",
                    "Vertical Center (Left -> Right Entry)",
                    "Vertical Center (Right -> Left Entry)",
                    "Horizontal Center (Bottom -> Top Entry)",
                    "Horizontal Center (Top -> Bottom Entry)",
                ],
                index=0,
            )
            lx1 = st.slider("Line Start X", 0.0, 1.0, float(cfg.line_start[0]), 0.02)
            ly1 = st.slider("Line Start Y", 0.0, 1.0, float(cfg.line_start[1]), 0.02)
            lx2 = st.slider("Line End X", 0.0, 1.0, float(cfg.line_end[0]), 0.02)
            ly2 = st.slider("Line End Y", 0.0, 1.0, float(cfg.line_end[1]), 0.02)
            invert_dir = st.checkbox(
                "Invert Inward Crossing Direction",
                value=bool(cfg.invert_crossing_direction),
            )
            point_mode = st.selectbox(
                "Crossing Reference Anchor",
                options=["bottom_center", "center"],
                index=0 if cfg.crossing_point_mode == "bottom_center" else 1,
            )
            cooldown_sec = st.slider(
                "Crossing Cooldown (seconds)",
                min_value=0.5,
                max_value=6.0,
                value=float(cfg.crossing_cooldown_sec),
                step=0.5,
            )

            st.markdown("##### Lighting Heuristic & Overlays")
            lighting_enabled = st.checkbox(
                "Enable 'LIGHTS ON - ROOM EMPTY' Visual Heuristic",
                value=bool(cfg.lighting_enabled),
            )
            lighting_thresh = st.slider(
                "Brightness Threshold (0-255)",
                min_value=50.0,
                max_value=220.0,
                value=float(cfg.lighting_brightness_threshold),
                step=5.0,
            )
            lighting_dur = st.slider(
                "Empty Lit Alert Duration (seconds)",
                min_value=2.0,
                max_value=60.0,
                value=float(cfg.lighting_empty_duration_sec),
                step=1.0,
            )
            o1, o2, o3 = st.columns(3)
            with o1:
                draw_motion = st.checkbox("Motion Boxes", value=bool(cfg.draw_motion_regions))
            with o2:
                draw_trails = st.checkbox("Track Trails", value=bool(cfg.draw_track_trails))
            with o3:
                draw_light_roi = st.checkbox("Lighting ROI", value=bool(cfg.draw_lighting_roi))

        submitted = st.form_submit_button("Apply Settings", type="primary")
        if submitted:
            if preset == "Vertical Center (Left -> Right Entry)":
                lx1, ly1, lx2, ly2, invert_dir = 0.50, 0.12, 0.50, 0.88, False
            elif preset == "Vertical Center (Right -> Left Entry)":
                lx1, ly1, lx2, ly2, invert_dir = 0.50, 0.12, 0.50, 0.88, True
            elif preset == "Horizontal Center (Bottom -> Top Entry)":
                lx1, ly1, lx2, ly2, invert_dir = 0.12, 0.55, 0.88, 0.55, False
            elif preset == "Horizontal Center (Top -> Bottom Entry)":
                lx1, ly1, lx2, ly2, invert_dir = 0.12, 0.55, 0.88, 0.55, True

            processor.apply_settings(
                confidence_threshold=conf_thresh,
                target_fps=target_fps,
                pose_enabled=pose_enabled,
                pose_every_n_frames=pose_every_n,
                motion_threshold_pct=motion_pct,
                blur_clear_threshold=blur_clear,
                blur_slightly_threshold=blur_slight,
                line_start=(lx1, ly1),
                line_end=(lx2, ly2),
                invert_crossing_direction=invert_dir,
                crossing_point_mode=point_mode,
                crossing_cooldown_sec=cooldown_sec,
                lighting_enabled=lighting_enabled,
                lighting_brightness_threshold=lighting_thresh,
                lighting_empty_duration_sec=lighting_dur,
                draw_motion_regions=draw_motion,
                draw_track_trails=draw_trails,
                draw_lighting_roi=draw_light_roi,
            )
            st.success("Configuration updated live without interrupting active tracking.")

    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    inject_enterprise_css()
    processor = _get_processor()
    nav = render_sidebar(processor)
    page = nav["page"]

    if page == "Settings":
        snap = processor.get_ui_snapshot()
        _render_header(snap)
        _render_settings_page(processor)
        return

    refresh_interval = 0.30 if (processor._is_running and not processor._is_paused) else None

    @st.fragment(run_every=refresh_interval)
    def _live_view_fragment() -> None:
        snap = processor.get_ui_snapshot()
        was_running = st.session_state.get("_was_running", False)
        st.session_state["_was_running"] = snap["is_running"]
        if was_running and not snap["is_running"]:
            st.rerun()

        _render_header(snap)

        if page == "Dashboard":
            render_dashboard_page(snap)
        elif page == "Live Monitoring":
            render_live_monitoring_page(snap)
        elif page == "Analytics":
            render_analytics_charts(snap, compact=False)
        elif page == "Event Log":
            render_event_log_panel(snap, max_rows=250)

    _live_view_fragment()


if __name__ == "__main__":
    main()
