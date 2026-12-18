"""Unit tests for OpenCV MOG2 motion detection."""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from motion_detector import MotionDetector


def test_no_motion_on_static_scene():
    detector = MotionDetector(var_threshold=25.0, min_contour_area=300, motion_threshold_pct=0.5)
    static_frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    cv2.rectangle(static_frame, (40, 40), (120, 120), (180, 180, 180), -1)

    for _ in range(5):
        res = detector.detect(static_frame)

    assert res.motion_detected is False
    assert res.motion_percentage == 0.0
    assert res.status_label == "No Motion"


def test_motion_detected_when_object_moves():
    detector = MotionDetector(var_threshold=20.0, min_contour_area=200, motion_threshold_pct=0.5)
    base = np.full((240, 320, 3), 40, dtype=np.uint8)

    # Establish static background
    for _ in range(6):
        detector.detect(base)

    # Introduce large moving bright object
    moving = base.copy()
    cv2.rectangle(moving, (100, 60), (200, 200), (240, 240, 240), -1)
    res = detector.detect(moving)

    assert res.motion_detected is True
    assert res.motion_percentage > 0.5
    assert len(res.motion_regions) >= 1
    assert res.status_label == "Motion Detected"

