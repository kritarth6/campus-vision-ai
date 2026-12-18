"""Alerting, lighting analysis, occupancy discrepancy monitoring, and event log."""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from utils import denormalize_roi, format_timestamp


@dataclass
class AlertEvent:
    """Single structured event entry for the live Event Log."""

    timestamp: float
    time_str: str
    track_id: str
    event_type: str
    description: str
    status: str  # "ENTRY", "EXIT", "WARNING", "ALERT", "INFO"


@dataclass
class LightingStatus:
    """Visual brightness estimate inside the configured ceiling/room ROI."""

    enabled: bool
    avg_brightness: float
    is_lit: bool
    lights_on_empty_alert: bool
    empty_lit_duration_sec: float
    roi_pixels: Tuple[int, int, int, int]


class AlertManager:
    """Manages in-memory alerts, lighting heuristic, and event logging."""

    def __init__(
        self,
        max_events: int = 250,
        lighting_enabled: bool = True,
        lighting_roi: Tuple[float, float, float, float] = (0.05, 0.05, 0.95, 0.35),
        lighting_brightness_threshold: float = 115.0,
        lighting_empty_duration_sec: float = 8.0,
        occupancy_discrepancy_threshold: int = 2,
        occupancy_discrepancy_hold_sec: float = 3.0,
        indicator_duration_sec: float = 2.5,
    ) -> None:
        self.max_events = max(20, int(max_events))
        self.lighting_enabled = bool(lighting_enabled)
        self.lighting_roi = lighting_roi
        self.lighting_brightness_threshold = float(lighting_brightness_threshold)
        self.lighting_empty_duration_sec = max(1.0, float(lighting_empty_duration_sec))
        self.occupancy_discrepancy_threshold = max(1, int(occupancy_discrepancy_threshold))
        self.occupancy_discrepancy_hold_sec = max(0.5, float(occupancy_discrepancy_hold_sec))
        self.indicator_duration_sec = max(0.5, float(indicator_duration_sec))

        self._events: Deque[AlertEvent] = deque(maxlen=self.max_events)
        self._empty_lit_since: Optional[float] = None
        self._lighting_alert_logged: bool = False

        self._discrepancy_since: Optional[float] = None
        self._discrepancy_active: bool = False
        self._discrepancy_logged: bool = False

        self._last_blur_log_time: float = -1e9
        self._last_entry_time: float = -1e9
        self._last_exit_time: float = -1e9

    def configure(
        self,
        lighting_enabled: Optional[bool] = None,
        lighting_roi: Optional[Tuple[float, float, float, float]] = None,
        lighting_brightness_threshold: Optional[float] = None,
        lighting_empty_duration_sec: Optional[float] = None,
        occupancy_discrepancy_threshold: Optional[int] = None,
    ) -> None:
        """Update configurable alert thresholds."""
        if lighting_enabled is not None:
            self.lighting_enabled = bool(lighting_enabled)
        if lighting_roi is not None:
            self.lighting_roi = lighting_roi
        if lighting_brightness_threshold is not None:
            self.lighting_brightness_threshold = float(lighting_brightness_threshold)
        if lighting_empty_duration_sec is not None:
            self.lighting_empty_duration_sec = max(1.0, float(lighting_empty_duration_sec))
        if occupancy_discrepancy_threshold is not None:
            self.occupancy_discrepancy_threshold = max(1, int(occupancy_discrepancy_threshold))

    def reset(self) -> None:
        """Clear all events and alert timers."""
        self._events.clear()
        self._empty_lit_since = None
        self._lighting_alert_logged = False
        self._discrepancy_since = None
        self._discrepancy_active = False
        self._discrepancy_logged = False
        self._last_blur_log_time = -1e9
        self._last_entry_time = -1e9
        self._last_exit_time = -1e9

    def log_event(
        self,
        event_type: str,
        description: str,
        status: str = "INFO",
        track_id: Optional[int] = None,
        timestamp: Optional[float] = None,
    ) -> None:
        """Append a real event to the bounded in-memory event log."""
        import time

        ts = timestamp if timestamp is not None else time.time()
        entry = AlertEvent(
            timestamp=ts,
            time_str=format_timestamp(ts),
            track_id=f"#{track_id}" if track_id is not None else "-",
            event_type=event_type,
            description=description,
            status=status,
        )
        self._events.appendleft(entry)

    def record_crossing(self, event_type: str, track_id: int, timestamp: float) -> None:
        """Record an ENTRY or EXIT indicator and log event."""
        if event_type == "ENTRY":
            self._last_entry_time = timestamp
            self.log_event(
                event_type="ENTRY",
                description=f"Person Track #{track_id} entered across doorway line.",
                status="ENTRY",
                track_id=track_id,
                timestamp=timestamp,
            )
        elif event_type == "EXIT":
            self._last_exit_time = timestamp
            self.log_event(
                event_type="EXIT",
                description=f"Person Track #{track_id} exited across doorway line.",
                status="EXIT",
                track_id=track_id,
                timestamp=timestamp,
            )

    def record_blur_warning(self, blur_score: float, timestamp: float) -> None:
        """Log blurry frame warning with throttling (at most once per 10s)."""
        if (timestamp - self._last_blur_log_time) >= 10.0:
            self._last_blur_log_time = timestamp
            self.log_event(
                event_type="FRAME_QUALITY",
                description=f"Blurry feed flagged for review (Laplacian score={blur_score:.1f}).",
                status="WARNING",
                timestamp=timestamp,
            )

    def evaluate_lighting(
        self, frame: np.ndarray, estimated_occupancy: int, timestamp: float
    ) -> LightingStatus:
        """
        Estimate room illumination from brightness inside the configured ROI and
        trigger LIGHTS ON - ROOM EMPTY if occupancy remains 0 past the threshold.
        """
        if frame is None or frame.size == 0:
            return LightingStatus(self.lighting_enabled, 0.0, False, False, 0.0, (0, 0, 1, 1))

        h, w = frame.shape[:2]
        roi_px = denormalize_roi(self.lighting_roi, w, h)
        x1, y1, x2, y2 = roi_px

        if not self.lighting_enabled:
            self._empty_lit_since = None
            self._lighting_alert_logged = False
            return LightingStatus(False, 0.0, False, False, 0.0, roi_px)

        crop = frame[y1:y2, x1:x2]
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        avg_brightness = float(np.mean(gray_crop))
        is_lit = avg_brightness >= self.lighting_brightness_threshold

        alert_active = False
        duration = 0.0
        if is_lit and estimated_occupancy == 0:
            if self._empty_lit_since is None:
                self._empty_lit_since = timestamp
            duration = max(0.0, timestamp - self._empty_lit_since)
            if duration >= self.lighting_empty_duration_sec:
                alert_active = True
                if not self._lighting_alert_logged:
                    self._lighting_alert_logged = True
                    self.log_event(
                        event_type="LIGHTS_ON_EMPTY",
                        description=(
                            f"LIGHTS ON - ROOM EMPTY (brightness={avg_brightness:.1f}, "
                            f"empty for {duration:.0f}s; daylight may affect estimate)."
                        ),
                        status="ALERT",
                        timestamp=timestamp,
                    )
        else:
            self._empty_lit_since = None
            self._lighting_alert_logged = False

        return LightingStatus(
            enabled=True,
            avg_brightness=round(avg_brightness, 1),
            is_lit=is_lit,
            lights_on_empty_alert=alert_active,
            empty_lit_duration_sec=round(duration, 1),
            roi_pixels=roi_px,
        )

    def evaluate_occupancy_discrepancy(
        self, estimated_occupancy: int, visible_people: int, timestamp: float
    ) -> Tuple[bool, str]:
        """
        Check whether entry/exit occupancy diverges significantly from visible
        people count without mutating occupancy counts.
        """
        diff = abs(estimated_occupancy - visible_people)
        if diff >= self.occupancy_discrepancy_threshold:
            if self._discrepancy_since is None:
                self._discrepancy_since = timestamp
            if (timestamp - self._discrepancy_since) >= self.occupancy_discrepancy_hold_sec:
                self._discrepancy_active = True
                msg = (
                    f"Occupancy count ({estimated_occupancy}) differs from visible "
                    f"tracked people ({visible_people}) by {diff}. Check doorway line "
                    f"placement or partial occlusion."
                )
                if not self._discrepancy_logged:
                    self._discrepancy_logged = True
                    self.log_event(
                        event_type="OCCUPANCY_DISCREPANCY",
                        description=msg,
                        status="WARNING",
                        timestamp=timestamp,
                    )
                return True, msg
        else:
            self._discrepancy_since = None
            self._discrepancy_active = False
            self._discrepancy_logged = False

        return False, ""

    def get_active_crossing_indicators(self, timestamp: float) -> Dict[str, bool]:
        """Return whether ENTRY DETECTED and/or EXIT DETECTED banner should show."""
        return {
            "entry_active": (timestamp - self._last_entry_time) <= self.indicator_duration_sec,
            "exit_active": (timestamp - self._last_exit_time) <= self.indicator_duration_sec,
        }

    def get_events(self) -> List[AlertEvent]:
        """Return snapshot list of logged events (newest first)."""
        return list(self._events)

