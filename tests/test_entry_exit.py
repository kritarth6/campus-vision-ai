"""Unit tests for virtual-line entry and exit detection."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from entry_exit import EntryExitDetector


def _make_track(track_id: int, cx: float, cy: float, w: float = 60.0, h: float = 160.0) -> dict:
    """Create a synthetic track dict whose bottom-center is (cx, cy)."""
    return {
        "track_id": track_id,
        "bbox": (cx - w / 2.0, cy - h, cx + w / 2.0, cy),
    }


def test_single_person_entry_and_exit():
    detector = EntryExitDetector(
        line_start=(0.5, 0.1),
        line_end=(0.5, 0.9),
        invert_direction=False,
        cooldown_sec=1.5,
    )
    W, H = 1000, 600

    # Appears on left side (x=250 -> 0.25): no crossing yet
    events = detector.update([_make_track(1, 250, 400)], W, H, timestamp=1.0)
    assert events == []

    # Moves across doorway line to right side (x=750 -> 0.75): ENTRY
    events = detector.update([_make_track(1, 750, 400)], W, H, timestamp=2.0)
    assert len(events) == 1
    assert events[0].event_type == "ENTRY"
    assert events[0].track_id == 1

    # Walks back across doorway line after cooldown (x=250): EXIT
    events = detector.update([_make_track(1, 250, 400)], W, H, timestamp=5.0)
    assert len(events) == 1
    assert events[0].event_type == "EXIT"
    assert events[0].track_id == 1


def test_duplicate_crossing_prevented_by_cooldown_and_deadband():
    detector = EntryExitDetector(
        line_start=(0.5, 0.1),
        line_end=(0.5, 0.9),
        cooldown_sec=2.0,
    )
    W, H = 1000, 600

    detector.update([_make_track(10, 300, 350)], W, H, timestamp=1.0)
    events = detector.update([_make_track(10, 700, 350)], W, H, timestamp=2.0)
    assert len(events) == 1
    assert events[0].event_type == "ENTRY"

    # Immediate wobble back and forth within cooldown must not fire duplicate/false events
    events = detector.update([_make_track(10, 400, 350)], W, H, timestamp=2.4)
    assert events == []
    events = detector.update([_make_track(10, 650, 350)], W, H, timestamp=2.8)
    assert events == []


def test_appearing_inside_room_does_not_trigger_entry():
    detector = EntryExitDetector(line_start=(0.5, 0.1), line_end=(0.5, 0.9))
    W, H = 1000, 600

    # Appears directly on inward side and stays there
    events1 = detector.update([_make_track(5, 800, 400)], W, H, timestamp=1.0)
    events2 = detector.update([_make_track(5, 830, 410)], W, H, timestamp=2.0)
    assert events1 == []
    assert events2 == []


def test_multiple_people_entering_leaving_and_crossing_paths():
    detector = EntryExitDetector(line_start=(0.5, 0.1), line_end=(0.5, 0.9), cooldown_sec=1.0)
    W, H = 1000, 600

    # Track 1 outside (left), Track 2 inside (right), Track 3 outside (left)
    detector.update(
        [_make_track(1, 300, 300), _make_track(2, 700, 300), _make_track(3, 280, 450)],
        W,
        H,
        timestamp=1.0,
    )

    # Track 1 & 3 enter while Track 2 exits (crossing paths across the line)
    events = detector.update(
        [_make_track(1, 680, 310), _make_track(2, 310, 310), _make_track(3, 660, 450)],
        W,
        H,
        timestamp=3.0,
    )
    by_id = {e.track_id: e.event_type for e in events}
    assert by_id == {1: "ENTRY", 2: "EXIT", 3: "ENTRY"}


def test_temporary_tracking_disappearance_preserves_crossing_state():
    detector = EntryExitDetector(
        line_start=(0.5, 0.1),
        line_end=(0.5, 0.9),
        state_ttl_sec=10.0,
    )
    W, H = 1000, 600

    # Track 7 starts outside
    detector.update([_make_track(7, 300, 400)], W, H, timestamp=1.0)

    # Temporarily disappears for 3 seconds
    assert detector.update([], W, H, timestamp=2.5) == []

    # Reappears on inside with same track ID -> still detects ENTRY
    events = detector.update([_make_track(7, 700, 400)], W, H, timestamp=4.0)
    assert len(events) == 1
    assert events[0].event_type == "ENTRY"

