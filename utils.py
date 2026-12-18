"""Shared utility functions for Campus Vision AI."""

from datetime import datetime
from typing import Tuple

import cv2
import numpy as np
import psutil


def format_timestamp(ts: float | None = None) -> str:
    """Format a UNIX timestamp (or current time) as HH:MM:SS."""
    dt = datetime.fromtimestamp(ts) if ts is not None else datetime.now()
    return dt.strftime("%H:%M:%S")


def clamp(value: float, low: float, high: float) -> float:
    """Clamp numeric value to [low, high]."""
    return max(low, min(high, value))


def resize_frame_keep_aspect(frame: np.ndarray, max_width: int) -> np.ndarray:
    """Resize frame proportionally if width exceeds max_width."""
    if frame is None or frame.size == 0 or max_width <= 0:
        return frame
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)


def denormalize_point(
    point_norm: Tuple[float, float], width: int, height: int
) -> Tuple[int, int]:
    """Convert normalized (x, y) in [0, 1] to pixel coordinates."""
    px = int(round(clamp(point_norm[0], 0.0, 1.0) * max(width - 1, 1)))
    py = int(round(clamp(point_norm[1], 0.0, 1.0) * max(height - 1, 1)))
    return px, py


def denormalize_roi(
    roi_norm: Tuple[float, float, float, float], width: int, height: int
) -> Tuple[int, int, int, int]:
    """Convert normalized (x1, y1, x2, y2) to valid pixel coordinates."""
    x1, y1, x2, y2 = roi_norm
    px1 = int(round(clamp(min(x1, x2), 0.0, 1.0) * width))
    py1 = int(round(clamp(min(y1, y2), 0.0, 1.0) * height))
    px2 = int(round(clamp(max(x1, x2), 0.0, 1.0) * width))
    py2 = int(round(clamp(max(y1, y2), 0.0, 1.0) * height))
    px2 = max(px1 + 1, min(px2, width))
    py2 = max(py1 + 1, min(py2, height))
    return px1, py1, px2, py2


def compute_bbox_center(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """Return (cx, cy) center of (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = bbox
    return (x1 + x2) * 0.5, (y1 + y2) * 0.5


def compute_bbox_bottom_center(
    bbox: Tuple[float, float, float, float]
) -> Tuple[float, float]:
    """Return bottom-center (cx, y2) of (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = bbox
    return (x1 + x2) * 0.5, float(y2)


def get_process_resource_usage() -> Tuple[float, float]:
    """Return (cpu_percent_approx, memory_mb) for the current Python process."""
    proc = psutil.Process()
    mem_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    cpu_pct = psutil.cpu_percent(interval=None)
    return float(cpu_pct), float(mem_mb)

