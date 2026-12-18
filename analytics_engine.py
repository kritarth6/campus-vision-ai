"""In-memory real-time attendance, occupancy, and posture analytics engine."""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Set

from entry_exit import CrossingEvent
from utils import format_timestamp


@dataclass
class AnalyticsSnapshot:
    """Point-in-time summary of live room analytics."""

    currently_present: int
    total_entries: int
    total_exits: int
    unique_entry_events: int
    currently_visible: int
    total_people_detected: int
    room_status: str  # "ROOM OCCUPIED" or "ROOM EMPTY"
    posture_counts: Dict[str, int] = field(default_factory=dict)
    timeseries: List[Dict] = field(default_factory=list)


class AnalyticsEngine:
    """Maintains all live attendance and session metrics strictly in memory."""

    POSTURE_LABELS = ("Seated", "Standing", "Moving", "Unknown")

    def __init__(
        self,
        max_timeseries_points: int = 300,
        timeseries_sample_sec: float = 1.0,
    ) -> None:
        self.max_timeseries_points = max(30, int(max_timeseries_points))
        self.timeseries_sample_sec = max(0.2, float(timeseries_sample_sec))

        self.currently_present: int = 0
        self.total_entries: int = 0
        self.total_exits: int = 0
        self._entered_track_ids: Set[int] = set()
        self._seen_track_ids: Set[int] = set()
        self._currently_visible: int = 0
        self._posture_counts: Dict[str, int] = {k: 0 for k in self.POSTURE_LABELS}

        self._timeseries: Deque[Dict] = deque(maxlen=self.max_timeseries_points)
        self._last_sample_time: float = -1e9

    def reset(self) -> None:
        """Reset all in-memory analytics counters and chart history."""
        self.currently_present = 0
        self.total_entries = 0
        self.total_exits = 0
        self._entered_track_ids.clear()
        self._seen_track_ids.clear()
        self._currently_visible = 0
        self._posture_counts = {k: 0 for k in self.POSTURE_LABELS}
        self._timeseries.clear()
        self._last_sample_time = -1e9

    def update(
        self,
        active_tracks: List[dict],
        crossing_events: List[CrossingEvent],
        motion_percentage: float,
        blur_score: float,
        timestamp: float,
    ) -> AnalyticsSnapshot:
        """Update attendance counters, posture tallies, and time-series buffers."""
        for event in crossing_events:
            if event.event_type == "ENTRY":
                self.total_entries += 1
                self.currently_present += 1
                self._entered_track_ids.add(event.track_id)
            elif event.event_type == "EXIT":
                self.total_exits += 1
                # Prevent negative occupancy under missed entries or occlusion.
                self.currently_present = max(0, self.currently_present - 1)

        self._currently_visible = len(active_tracks)
        posture_counts = {k: 0 for k in self.POSTURE_LABELS}

        for trk in active_tracks:
            tid = int(trk["track_id"])
            self._seen_track_ids.add(tid)
            posture = trk.get("posture", "Unknown")
            if posture not in posture_counts:
                posture = "Unknown"
            posture_counts[posture] += 1

        self._posture_counts = posture_counts

        if (timestamp - self._last_sample_time) >= self.timeseries_sample_sec:
            self._last_sample_time = timestamp
            self._timeseries.append(
                {
                    "timestamp": timestamp,
                    "time": format_timestamp(timestamp),
                    "occupancy": self.currently_present,
                    "visible": self._currently_visible,
                    "entries": self.total_entries,
                    "exits": self.total_exits,
                    "motion_pct": round(float(motion_percentage), 2),
                    "blur_score": round(float(blur_score), 2),
                    "seated": posture_counts["Seated"],
                    "standing": posture_counts["Standing"],
                    "moving": posture_counts["Moving"],
                    "unknown": posture_counts["Unknown"],
                }
            )

        return self.get_snapshot()

    def get_snapshot(self) -> AnalyticsSnapshot:
        """Return an immutable-friendly snapshot of current metrics."""
        room_status = "ROOM OCCUPIED" if self.currently_present > 0 else "ROOM EMPTY"
        return AnalyticsSnapshot(
            currently_present=self.currently_present,
            total_entries=self.total_entries,
            total_exits=self.total_exits,
            unique_entry_events=len(self._entered_track_ids),
            currently_visible=self._currently_visible,
            total_people_detected=len(self._seen_track_ids),
            room_status=room_status,
            posture_counts=dict(self._posture_counts),
            timeseries=list(self._timeseries),
        )

