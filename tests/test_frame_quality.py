"""Unit tests for Laplacian variance blur and frame quality detection."""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from frame_quality import FrameQualityMonitor


def _make_sharp_checkerboard(h: int = 240, w: int = 320, block: int = 16) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(0, h, block):
        for x in range(0, w, block):
            if ((x // block) + (y // block)) % 2 == 0:
                img[y : y + block, x : x + block] = 240
    return img


def test_clear_frame_classification():
    monitor = FrameQualityMonitor(clear_threshold=110.0, slightly_threshold=45.0)
    sharp = _make_sharp_checkerboard()
    res = monitor.evaluate(sharp)

    assert res.status == FrameQualityMonitor.STATUS_CLEAR
    assert res.is_blurry is False
    assert res.blur_score >= 110.0
    assert res.quality_warning_count == 0


def test_blurry_frame_flagged_and_counted():
    monitor = FrameQualityMonitor(clear_threshold=110.0, slightly_threshold=45.0)
    sharp = _make_sharp_checkerboard()
    blurry = cv2.GaussianBlur(sharp, (25, 25), 9.0)
    res = monitor.evaluate(blurry)

    assert res.status == FrameQualityMonitor.STATUS_BLURRY
    assert res.is_blurry is True
    assert res.blur_score < 45.0
    assert res.quality_warning_count == 1

