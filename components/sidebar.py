"""Sidebar navigation and video source controls for Campus Vision AI."""

import os
import tempfile
from typing import Dict

import streamlit as st

from camera_manager import CameraManager


def _save_uploaded_video(uploaded_file) -> str:
    """Persist uploaded video bytes to a managed temporary file for cv2.VideoCapture."""
    prev_path = st.session_state.get("uploaded_video_path")
    prev_sig = st.session_state.get("uploaded_video_sig")
    sig = f"{uploaded_file.name}:{uploaded_file.size}"

    if prev_path and prev_sig == sig and os.path.exists(prev_path):
        return prev_path

    if prev_path and os.path.exists(prev_path):
        try:
            os.remove(prev_path)
        except OSError:
            pass

    suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"
    fd, tmp_path = tempfile.mkstemp(prefix="campus_vision_", suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.session_state["uploaded_video_path"] = tmp_path
    st.session_state["uploaded_video_sig"] = sig
    return tmp_path


def render_sidebar(processor) -> Dict:
    """Render navigation, video source controls, and live playback buttons."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 4px 0 12px 0; border-bottom: 1px solid #E2E8F0; margin-bottom: 12px;">
                <div style="font-size: 1.08rem; font-weight: 800; color: #0F172A; letter-spacing: -0.01em;">
                    CAMPUS VISION AI
                </div>
                <div style="font-size: 0.78rem; color: #2563EB; font-weight: 600;">
                    Smart Campus CCTV Analytics
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=["Dashboard", "Live Monitoring", "Analytics", "Event Log", "Settings"],
            key="nav_page",
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("#### Video Source Controls")

        source_type = st.selectbox(
            "Input Source",
            options=[
                CameraManager.SOURCE_WEBCAM,
                CameraManager.SOURCE_UPLOAD,
                CameraManager.SOURCE_RTSP,
            ],
            key="video_source_type",
        )

        source_value = 0
        loop_video = False

        if source_type == CameraManager.SOURCE_WEBCAM:
            source_value = st.number_input(
                "Webcam Device Index",
                min_value=0,
                max_value=8,
                value=0,
                step=1,
                key="webcam_index",
            )
        elif source_type == CameraManager.SOURCE_UPLOAD:
            uploaded = st.file_uploader(
                "Upload MP4 / AVI / MOV",
                type=["mp4", "avi", "mov"],
                key="uploaded_video_file",
            )
            loop_video = st.checkbox(
                "Loop Uploaded Video",
                value=False,
                key="loop_uploaded_video",
            )
            if uploaded is not None:
                source_value = _save_uploaded_video(uploaded)
            else:
                source_value = st.session_state.get("uploaded_video_path", "")
        else:
            source_value = st.text_input(
                "RTSP Stream URL",
                placeholder="rtsp://user:pass@ip:554/stream",
                key="rtsp_url",
            )

        snap = processor.get_ui_snapshot()
        is_running = snap["is_running"]
        is_paused = snap["is_paused"]

        c1, c2 = st.columns(2)
        with c1:
            start_clicked = st.button(
                "Start",
                type="primary",
                use_container_width=True,
                disabled=is_running and not is_paused,
            )
        with c2:
            stop_clicked = st.button(
                "Stop",
                use_container_width=True,
                disabled=not is_running,
            )

        c3, c4 = st.columns(2)
        with c3:
            if is_paused:
                pause_resume_clicked = st.button(
                    "Resume",
                    use_container_width=True,
                    disabled=not is_running,
                )
            else:
                pause_resume_clicked = st.button(
                    "Pause",
                    use_container_width=True,
                    disabled=not is_running,
                )
        with c4:
            reset_clicked = st.button(
                "Reset Analytics",
                use_container_width=True,
            )

        if start_clicked:
            if source_type == CameraManager.SOURCE_UPLOAD and not source_value:
                st.warning("Please upload an MP4, AVI, or MOV file first.")
            elif source_type == CameraManager.SOURCE_RTSP and not str(source_value).strip():
                st.warning("Please enter a valid RTSP stream URL.")
            else:
                ok, msg = processor.start(source_type, source_value, loop_video=loop_video)
                if not ok:
                    st.error(msg)

        if stop_clicked:
            processor.stop()

        if pause_resume_clicked:
            if is_paused:
                processor.resume()
            else:
                processor.pause()

        if reset_clicked:
            processor.reset_analytics()
            st.toast("Session analytics reset.", icon="✅")

        st.markdown("---")
        st.caption(
            f"Status: **{snap['camera_status']}**  \n"
            f"Device: **{snap['device']}**  \n"
            f"Tip: Align the virtual doorway line across a visible entrance for reliable counting."
        )

    return {
        "page": page,
        "source_type": source_type,
        "source_value": source_value,
        "loop_video": loop_video,
    }

