"""Unit tests for attendance analytics, occupancy, lighting alerts, and reset."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from alert_manager import AlertManager
from analytics_engine import AnalyticsEngine
from camera_manager import CameraManager
from entry_exit import CrossingEvent


def test_occupancy_non_negative_and_unique_entries():
    engine = AnalyticsEngine(timeseries_sample_sec=0.5)

    # Exit when occupancy is 0 must not go negative
    exit_event = CrossingEvent(1, "EXIT", 1.0, (0.2, 0.5), "exit")
    snap = engine.update([], [exit_event], motion_percentage=1.2, blur_score=150.0, timestamp=1.0)
    assert snap.currently_present == 0
    assert snap.total_exits == 1
    assert snap.room_status == "ROOM EMPTY"

    # Two entries (Track 2 once, Track 3 twice)
    e1 = CrossingEvent(2, "ENTRY", 2.0, (0.7, 0.5), "entry")
    e2 = CrossingEvent(3, "ENTRY", 3.0, (0.7, 0.5), "entry")
    e3 = CrossingEvent(3, "ENTRY", 6.0, (0.7, 0.5), "entry")

    tracks = [
        {"track_id": 2, "posture": "Seated"},
        {"track_id": 3, "posture": "Standing"},
    ]
    snap = engine.update(tracks, [e1, e2], motion_percentage=3.0, blur_score=140.0, timestamp=3.0)
    assert snap.currently_present == 2
    assert snap.total_entries == 2
    assert snap.unique_entry_events == 2
    assert snap.currently_visible == 2
    assert snap.room_status == "ROOM OCCUPIED"
    assert snap.posture_counts["Seated"] == 1
    assert snap.posture_counts["Standing"] == 1

    # Re-entry by Track 3 increments total_entries but keeps unique_entry_events at 2
    snap = engine.update(tracks, [e3], motion_percentage=2.0, blur_score=140.0, timestamp=6.0)
    assert snap.total_entries == 3
    assert snap.unique_entry_events == 2
    assert snap.currently_present == 3

    # Reset clears everything
    engine.reset()
    snap_reset = engine.get_snapshot()
    assert snap_reset.currently_present == 0
    assert snap_reset.total_entries == 0
    assert snap_reset.total_exits == 0
    assert snap_reset.unique_entry_events == 0
    assert snap_reset.total_people_detected == 0
    assert snap_reset.room_status == "ROOM EMPTY"


def test_lights_on_room_empty_and_discrepancy_alerts():
    alerts = AlertManager(
        lighting_enabled=True,
        lighting_brightness_threshold=110.0,
        lighting_empty_duration_sec=5.0,
        occupancy_discrepancy_threshold=2,
        occupancy_discrepancy_hold_sec=2.0,
    )
    bright_frame = np.full((240, 320, 3), 200, dtype=np.uint8)

    # Lit & empty at t=0 -> timer starts, no alert yet
    st1 = alerts.evaluate_lighting(bright_frame, estimated_occupancy=0, timestamp=10.0)
    assert st1.is_lit is True
    assert st1.lights_on_empty_alert is False

    # Still lit & empty at t=16 (>= 5s) -> alert fires
    st2 = alerts.evaluate_lighting(bright_frame, estimated_occupancy=0, timestamp=16.0)
    assert st2.lights_on_empty_alert is True

    # Once room becomes occupied, alert clears
    st3 = alerts.evaluate_lighting(bright_frame, estimated_occupancy=1, timestamp=17.0)
    assert st3.lights_on_empty_alert is False

    # Discrepancy check: estimated=0, visible=3 for >= 2s
    warn1, _ = alerts.evaluate_occupancy_discrepancy(0, 3, timestamp=20.0)
    assert warn1 is False
    warn2, msg = alerts.evaluate_occupancy_discrepancy(0, 3, timestamp=23.0)
    assert warn2 is True
    assert "differs" in msg


def test_camera_disconnection_and_cleanup():
    cam = CameraManager(reconnect_attempts=1, reconnect_delay_sec=0.5)
    ok, msg = cam.start(CameraManager.SOURCE_UPLOAD, "nonexistent_video_file.mp4")
    assert ok is False
    assert cam.status == "Error"
    assert "Unable to open" in msg

    ok_rtsp, msg_rtsp = cam.start(CameraManager.SOURCE_RTSP, "")
    assert ok_rtsp is False
    assert cam.status == "Error"

    cam.stop()
    assert cam.status == "Disconnected"


