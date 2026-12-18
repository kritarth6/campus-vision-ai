"""Multi-person tracking using Ultralytics ByteTrack with rich track state."""

from collections import deque
from dataclasses import dataclass, field
import math
from types import SimpleNamespace
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

from detector import DetectionOutput
from utils import compute_bbox_center


@dataclass
class TrackedPerson:
    """Maintained state for a single tracked person across frames."""

    track_id: int
    bbox: Tuple[float, float, float, float]
    conf: float
    center: Tuple[float, float]
    prev_position: Tuple[float, float]
    curr_position: Tuple[float, float]
    last_seen_ts: float
    movement_history: Deque[Tuple[float, float, float]] = field(default_factory=deque)
    status: str = "active"  # "active", "lost", "expired"
    speed_norm_per_sec: float = 0.0
    posture: str = "Unknown"


class _DetectionBatchAdapter:
    """Minimal NumPy-backed container matching Ultralytics BYTETracker input API."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask) -> "_DetectionBatchAdapter":
        return _DetectionBatchAdapter(self.xywh[mask], self.conf[mask], self.cls[mask])


class PersonTracker:
    """
    Wraps Ultralytics BYTETracker and maintains per-ID trajectory, speed,
    expiration, and status metadata across frames.
    """

    def __init__(
        self,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.50,
        track_buffer: int = 45,
        match_thresh: float = 0.80,
        track_expiration_sec: float = 6.0,
        movement_history_len: int = 45,
    ) -> None:
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.new_track_thresh = float(new_track_thresh)
        self.track_buffer = int(track_buffer)
        self.match_thresh = float(match_thresh)
        self.track_expiration_sec = max(1.0, float(track_expiration_sec))
        self.movement_history_len = max(5, int(movement_history_len))

        self._tracker = self._build_bytetracker()
        self._tracks: Dict[int, TrackedPerson] = {}

    def _build_bytetracker(self) -> BYTETracker:
        args = SimpleNamespace(
            track_high_thresh=self.track_high_thresh,
            track_low_thresh=self.track_low_thresh,
            new_track_thresh=self.new_track_thresh,
            track_buffer=self.track_buffer,
            match_thresh=self.match_thresh,
            fuse_score=True,
        )
        return BYTETracker(args)

    def update_thresholds(self, track_high_thresh: Optional[float] = None) -> None:
        """Update high-confidence tracking threshold dynamically."""
        if track_high_thresh is not None:
            val = max(0.1, min(0.95, float(track_high_thresh)))
            self.track_high_thresh = val
            self.new_track_thresh = max(val, self.new_track_thresh)
            self._tracker.args.track_high_thresh = val
            self._tracker.args.new_track_thresh = self.new_track_thresh

    def reset(self) -> None:
        """Reset ByteTrack internal state and active track dictionary."""
        self._tracker = self._build_bytetracker()
        self._tracks.clear()

    def update(
        self,
        detections: DetectionOutput,
        frame: np.ndarray,
        timestamp: float,
    ) -> List[TrackedPerson]:
        """Associate detections with ByteTrack and update per-track history."""
        h, w = frame.shape[:2]
        frame_diag = math.hypot(float(max(1, w)), float(max(1, h)))

        batch = _DetectionBatchAdapter(detections.xywh, detections.conf, detections.cls)
        tracked_arr = self._tracker.update(batch, img=frame)

        active_ids = set()
        active_tracks: List[TrackedPerson] = []

        if tracked_arr is not None and len(tracked_arr) > 0:
            for row in tracked_arr:
                x1, y1, x2, y2, track_id, score = (
                    float(row[0]),
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    int(row[4]),
                    float(row[5]),
                )
                bbox = (
                    max(0.0, x1),
                    max(0.0, y1),
                    min(float(w), x2),
                    min(float(h), y2),
                )
                center = compute_bbox_center(bbox)
                active_ids.add(track_id)

                existing = self._tracks.get(track_id)
                if existing is None:
                    history: Deque[Tuple[float, float, float]] = deque(
                        maxlen=self.movement_history_len
                    )
                    history.append((center[0], center[1], timestamp))
                    tp = TrackedPerson(
                        track_id=track_id,
                        bbox=bbox,
                        conf=score,
                        center=center,
                        prev_position=center,
                        curr_position=center,
                        last_seen_ts=timestamp,
                        movement_history=history,
                        status="active",
                        speed_norm_per_sec=0.0,
                    )
                    self._tracks[track_id] = tp
                else:
                    existing.prev_position = existing.curr_position
                    existing.curr_position = center
                    existing.center = center
                    existing.bbox = bbox
                    existing.conf = score
                    existing.status = "active"

                    # Compute smoothed speed over recent ~0.4-0.8s window to avoid single-frame jitter.
                    speed = 0.0
                    for hx, hy, hts in existing.movement_history:
                        dt = timestamp - hts
                        if dt >= 0.25:
                            dist = math.hypot(center[0] - hx, center[1] - hy)
                            speed = (dist / frame_diag) / dt
                    if speed == 0.0 and (timestamp - existing.last_seen_ts) > 1e-3:
                        dt = timestamp - existing.last_seen_ts
                        dist = math.hypot(
                            center[0] - existing.prev_position[0],
                            center[1] - existing.prev_position[1],
                        )
                        speed = (dist / frame_diag) / dt

                    existing.speed_norm_per_sec = round(speed, 4)
                    existing.last_seen_ts = timestamp
                    existing.movement_history.append((center[0], center[1], timestamp))
                    tp = existing

                active_tracks.append(tp)

        # Mark missing tracks as lost and prune expired tracks cleanly.
        expired_ids = []
        for tid, trk in self._tracks.items():
            if tid not in active_ids:
                age = timestamp - trk.last_seen_ts
                if age > self.track_expiration_sec:
                    trk.status = "expired"
                    expired_ids.append(tid)
                else:
                    trk.status = "lost"

        for tid in expired_ids:
            del self._tracks[tid]

        return active_tracks

    def get_all_tracked_dict(self) -> Dict[int, TrackedPerson]:
        """Return currently retained track dictionary (active + recently lost)."""
        return dict(self._tracks)

