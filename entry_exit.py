"""Virtual-line-based entry and exit detection with hysteresis and cooldown."""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

from utils import clamp, compute_bbox_bottom_center, compute_bbox_center


@dataclass
class CrossingEvent:
    """Represents a validated virtual-line crossing event."""

    track_id: int
    event_type: str  # "ENTRY" or "EXIT"
    timestamp: float
    point_norm: Tuple[float, float]
    description: str


@dataclass
class _TrackCrossingState:
    """Internal per-track state for virtual-line crossing detection."""

    last_confirmed_side: Optional[int] = None  # +1 or -1
    last_confirmed_pos: Optional[Tuple[float, float]] = None
    last_seen_time: float = 0.0
    last_event_time: float = -1e9
    last_event_type: Optional[str] = None


class EntryExitDetector:
    """
    Detects inward (ENTRY) and outward (EXIT) crossings across a configurable
    virtual doorway line.

    Note: Reliable counting requires the camera view to have a reasonably visible
    doorway or threshold where people cross from one side of the virtual line
    to the other.
    """

    def __init__(
        self,
        line_start: Tuple[float, float] = (0.50, 0.12),
        line_end: Tuple[float, float] = (0.50, 0.88),
        invert_direction: bool = False,
        point_mode: str = "bottom_center",
        deadband_norm: float = 0.012,
        cooldown_sec: float = 2.0,
        state_ttl_sec: float = 12.0,
    ) -> None:
        self.line_start = (clamp(line_start[0], 0.0, 1.0), clamp(line_start[1], 0.0, 1.0))
        self.line_end = (clamp(line_end[0], 0.0, 1.0), clamp(line_end[1], 0.0, 1.0))
        self.invert_direction = bool(invert_direction)
        self.point_mode = point_mode if point_mode in ("center", "bottom_center") else "bottom_center"
        self.deadband_norm = max(0.001, float(deadband_norm))
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.state_ttl_sec = max(2.0, float(state_ttl_sec))
        self._states: Dict[int, _TrackCrossingState] = {}

    def configure(
        self,
        line_start: Optional[Tuple[float, float]] = None,
        line_end: Optional[Tuple[float, float]] = None,
        invert_direction: Optional[bool] = None,
        point_mode: Optional[str] = None,
        cooldown_sec: Optional[float] = None,
    ) -> None:
        """Update virtual line geometry and behavior without clearing unrelated state."""
        line_changed = False
        if line_start is not None:
            new_start = (clamp(line_start[0], 0.0, 1.0), clamp(line_start[1], 0.0, 1.0))
            if new_start != self.line_start:
                self.line_start = new_start
                line_changed = True
        if line_end is not None:
            new_end = (clamp(line_end[0], 0.0, 1.0), clamp(line_end[1], 0.0, 1.0))
            if new_end != self.line_end:
                self.line_end = new_end
                line_changed = True
        if invert_direction is not None:
            self.invert_direction = bool(invert_direction)
        if point_mode in ("center", "bottom_center"):
            self.point_mode = point_mode
        if cooldown_sec is not None:
            self.cooldown_sec = max(0.0, float(cooldown_sec))

        if line_changed:
            # Reset side anchors if user moved the doorway line so relocation doesn't trigger fake crossings.
            self._states.clear()

    def reset(self) -> None:
        """Clear all per-track crossing state."""
        self._states.clear()

    def _signed_distance(self, pt: Tuple[float, float]) -> float:
        """Signed perpendicular distance from point to line_start -> line_end."""
        x1, y1 = self.line_start
        x2, y2 = self.line_end
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return 0.0
        return (dx * (pt[1] - y1) - dy * (pt[0] - x1)) / length

    def _classify_side(self, pt: Tuple[float, float]) -> Optional[int]:
        """Return +1, -1, or None if inside the hysteresis deadband."""
        dist = self._signed_distance(pt)
        if dist > self.deadband_norm:
            return 1
        if dist < -self.deadband_norm:
            return -1
        return None

    def _crosses_segment(
        self, p1: Tuple[float, float], p2: Tuple[float, float]
    ) -> bool:
        """
        Verify that segment p1->p2 crosses the virtual doorway line within
        a small margin [ -0.15, 1.15 ] along the doorway segment.
        """
        ax, ay = self.line_start
        bx, by = self.line_end
        rx = bx - ax
        ry = by - ay
        sx = p2[0] - p1[0]
        sy = p2[1] - p1[1]

        denom = rx * sy - ry * sx
        if abs(denom) < 1e-8:
            return False

        qpx = p1[0] - ax
        qpy = p1[1] - ay
        t = (qpx * sy - qpy * sx) / denom  # along doorway line A->B
        u = (qpx * ry - qpy * rx) / denom  # along track movement p1->p2

        return (-0.15 <= t <= 1.15) and (-0.05 <= u <= 1.05)

    def get_inward_unit_normal(self) -> Tuple[float, float]:
        """Return normalized 2D vector pointing toward the INWARD (ENTRY) side."""
        x1, y1 = self.line_start
        x2, y2 = self.line_end
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return (1.0, 0.0)
        # Positive signed_distance corresponds to (-dy, dx) / length.
        nx = -dy / length
        ny = dx / length
        if self.invert_direction:
            return (nx, ny)
        return (-nx, -ny)

    def _extract_reference_point_norm(
        self, bbox: Tuple[float, float, float, float], frame_width: int, frame_height: int
    ) -> Tuple[float, float]:
        """Extract normalized tracking anchor point from pixel bbox."""
        if self.point_mode == "center":
            px, py = compute_bbox_center(bbox)
        else:
            px, py = compute_bbox_bottom_center(bbox)
        w = float(max(1, frame_width))
        h = float(max(1, frame_height))
        return (clamp(px / w, 0.0, 1.0), clamp(py / h, 0.0, 1.0))

    def update(
        self,
        tracked_objects: List[dict],
        frame_width: int,
        frame_height: int,
        timestamp: float,
    ) -> List[CrossingEvent]:
        """
        Evaluate tracked people against the virtual doorway line.

        Each item in tracked_objects must provide `track_id` and `bbox` (x1, y1, x2, y2).
        """
        events: List[CrossingEvent] = []
        active_ids = set()

        for obj in tracked_objects:
            track_id = int(obj["track_id"])
            bbox = obj["bbox"]
            active_ids.add(track_id)

            pt_norm = self._extract_reference_point_norm(bbox, frame_width, frame_height)
            side = self._classify_side(pt_norm)

            state = self._states.get(track_id)
            if state is None:
                state = _TrackCrossingState(
                    last_confirmed_side=side,
                    last_confirmed_pos=pt_norm if side is not None else None,
                    last_seen_time=timestamp,
                )
                self._states[track_id] = state
                continue

            state.last_seen_time = timestamp

            if side is None:
                # Inside deadband: wait until track clearly exits the neutral zone.
                continue

            if state.last_confirmed_side is None or state.last_confirmed_pos is None:
                state.last_confirmed_side = side
                state.last_confirmed_pos = pt_norm
                continue

            # Ignore jitter during crossing cooldown window.
            if (timestamp - state.last_event_time) < self.cooldown_sec:
                continue

            if side != state.last_confirmed_side:
                if self._crosses_segment(state.last_confirmed_pos, pt_norm):
                    # Default inward: +1 -> -1 (e.g. left-to-right on top-to-bottom line,
                    # or bottom-to-top on left-to-right line? Wait: check direction!)
                    # When invert_direction=False: transitioning +1 -> -1 is ENTRY.
                    # When invert_direction=True: transitioning -1 -> +1 is ENTRY.
                    entered = (side == -1) if not self.invert_direction else (side == 1)
                    event_type = "ENTRY" if entered else "EXIT"

                    state.last_event_time = timestamp
                    state.last_event_type = event_type
                    events.append(
                        CrossingEvent(
                            track_id=track_id,
                            event_type=event_type,
                            timestamp=timestamp,
                            point_norm=pt_norm,
                            description=(
                                f"Track #{track_id} crossed virtual doorway ({event_type})"
                            ),
                        )
                    )

                state.last_confirmed_side = side
                state.last_confirmed_pos = pt_norm
            else:
                state.last_confirmed_pos = pt_norm

        # Prune stale crossing states after TTL so temporary occlusions keep state
        # while expired tracks don't leak memory.
        stale_ids = [
            tid
            for tid, st in self._states.items()
            if tid not in active_ids and (timestamp - st.last_seen_time) > self.state_ttl_sec
        ]
        for tid in stale_ids:
            del self._states[tid]

        return events

