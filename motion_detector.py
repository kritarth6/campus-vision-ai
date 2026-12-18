"""Real-time motion detection using OpenCV MOG2 background subtraction."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class MotionResult:
    """Result of motion analysis on a single video frame."""

    motion_detected: bool
    motion_percentage: float
    motion_regions: List[Tuple[int, int, int, int]] = field(default_factory=list)
    status_label: str = "No Motion"


class MotionDetector:
    """Detects foreground motion while suppressing noise and shadows."""

    def __init__(
        self,
        var_threshold: float = 28.0,
        min_contour_area: int = 450,
        motion_threshold_pct: float = 1.0,
        history: int = 300,
    ) -> None:
        self.var_threshold = var_threshold
        self.min_contour_area = min_contour_area
        self.motion_threshold_pct = motion_threshold_pct
        self.history = history
        self._bg_subtractor = self._create_subtractor()
        self._last_shape: Optional[Tuple[int, int]] = None
        self._frame_count: int = 0
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _create_subtractor(self) -> cv2.BackgroundSubtractorMOG2:
        return cv2.createBackgroundSubtractorMOG2(
            history=self.history,
            varThreshold=self.var_threshold,
            detectShadows=True,
        )

    def update_thresholds(
        self,
        var_threshold: Optional[float] = None,
        min_contour_area: Optional[int] = None,
        motion_threshold_pct: Optional[float] = None,
    ) -> None:
        """Update configurable motion thresholds dynamically."""
        if var_threshold is not None and var_threshold != self.var_threshold:
            self.var_threshold = var_threshold
            self._bg_subtractor.setVarThreshold(var_threshold)
        if min_contour_area is not None:
            self.min_contour_area = max(50, int(min_contour_area))
        if motion_threshold_pct is not None:
            self.motion_threshold_pct = max(0.05, float(motion_threshold_pct))

    def reset(self) -> None:
        """Reset background model and frame counter."""
        self._bg_subtractor = self._create_subtractor()
        self._last_shape = None
        self._frame_count = 0

    def detect(self, frame: np.ndarray) -> MotionResult:
        """Analyze a BGR frame and return motion percentage and regions."""
        if frame is None or frame.size == 0:
            return MotionResult(False, 0.0, [], "No Motion")

        h, w = frame.shape[:2]
        if self._last_shape is not None and self._last_shape != (h, w):
            self.reset()
        self._last_shape = (h, w)
        self._frame_count += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        fg_mask = self._bg_subtractor.apply(blurred)

        # Warm-up frame establishes background reference without triggering spike.
        if self._frame_count == 1:
            return MotionResult(False, 0.0, [], "No Motion")

        # Keep only strong foreground (255), discarding MOG2 shadow pixels (127).
        _, clean_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, self._kernel)
        clean_mask = cv2.dilate(clean_mask, self._kernel, iterations=2)

        contours, _ = cv2.findContours(
            clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        regions: List[Tuple[int, int, int, int]] = []
        moving_area = 0.0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_contour_area:
                continue
            x, y, cw, ch = cv2.boundingRect(contour)
            regions.append((x, y, x + cw, y + ch))
            moving_area += area

        total_area = float(max(1, h * w))
        # Use bounding contour area ratio capped at 100% for stable interpretation.
        motion_pct = min(100.0, (moving_area / total_area) * 100.0)
        motion_detected = motion_pct >= self.motion_threshold_pct and len(regions) > 0

        return MotionResult(
            motion_detected=motion_detected,
            motion_percentage=round(motion_pct, 2),
            motion_regions=regions,
            status_label="Motion Detected" if motion_detected else "No Motion",
        )

