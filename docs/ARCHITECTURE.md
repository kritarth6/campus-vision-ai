# Campus Vision AI — System Architecture

## 1. Overview

Campus Vision AI is a real-time, database-free video analytics application built for live laptop demonstration. It converts a webcam feed, uploaded video file, or RTSP CCTV stream into real-time occupancy, doorway entry/exit counts, motion telemetry, frame sharpness diagnostics, posture breakdown, and lighting alerts—all computed strictly from live frame processing and maintained in memory.

## 2. Pipeline Data Flow

```mermaid
flowchart LR
    CAM["CameraManager (Webcam / Video / RTSP)"] -->|"Bounded Queue (maxsize=2)"| PROC["VideoProcessor Worker Thread"]
    PROC --> FQ["FrameQualityMonitor (Laplacian Variance)"]
    PROC --> MOT["MotionDetector (OpenCV MOG2)"]
    PROC --> DET["PersonDetector (YOLOv8n, class=0)"]
    DET --> TRK["PersonTracker (ByteTrack + State)"]
    TRK --> POSE["PostureEstimator (YOLOv8n-pose + Velocity)"]
    TRK --> EE["EntryExitDetector (Virtual Line + Cooldown)"]
    EE --> ANA["AnalyticsEngine (In-Memory Counters & Series)"]
    POSE --> ANA
    FQ --> ALT["AlertManager (Events, Discrepancy, Lights-On ROI)"]
    EE --> ALT
    ANA --> ALT
    PROC -->|"Thread-Safe Snapshot"| UI["Streamlit UI (@st.fragment)"]
```

## 3. Core Modules

| Module | Responsibility |
| --- | --- |
| `camera_manager.py` | Thread-safe `cv2.VideoCapture` ingestion for Webcam, RTSP, and time-paced frame-by-frame video file playback; auto-reconnect for live streams and proper cleanup. |
| `detector.py` | Loads pretrained `yolov8n.pt` once, runs person-only inference (`classes=[0]`) on CPU or CUDA, and preserves low-confidence boxes down to `track_low_thresh` for ByteTrack second-stage matching. |
| `tracker.py` | Integrates `ultralytics.trackers.byte_tracker.BYTETracker`, maintaining bbox, center, previous/current position, last-seen timestamp, movement history, normalized speed, and track expiration. |
| `entry_exit.py` | Virtual doorway crossing engine using normalized coordinates, signed perpendicular distance with deadband hysteresis, segment intersection verification, and per-track crossing cooldown. |
| `motion_detector.py` | OpenCV `MOG2` background subtraction with shadow suppression (`thresh=200`), morphological noise filtering, contour bounding boxes, and motion percentage. |
| `frame_quality.py` | Computes Laplacian variance per frame (`CLEAR`, `SLIGHTLY BLURRY`, `BLURRY - FLAG FOR REVIEW`) and maintains a warning counter without halting inference. |
| `posture_estimator.py` | Combines track velocity (`Moving`) with pretrained `yolov8n-pose.pt` 17-keypoint geometry (`Seated` vs `Standing`), defaulting to `Unknown` when torso/legs are occluded or ambiguous. |
| `analytics_engine.py` | Pure in-memory session state tracking `currently_present` (non-negative), `total_entries`, `total_exits`, `unique_entry_events`, `currently_visible`, `total_people_detected`, posture counts, and time-series points. |
| `alert_manager.py` | Bounded in-memory event log, `ENTRY DETECTED` / `EXIT DETECTED` banners, occupancy discrepancy warning, and the secondary `LIGHTS ON - ROOM EMPTY` ROI brightness heuristic. |
| `video_processor.py` | Coordinates the pipeline in a controlled background worker thread targeting 5–10 FPS, renders OpenCV overlays, and exposes thread-safe snapshots to Streamlit. |
| `components/*` & `app.py` | Enterprise SaaS Streamlit dashboard using `@st.fragment(run_every=0.30)` for smooth updates without reloading models or resetting session state. |

## 4. Operational Notes & Constraints

- **Doorway Visibility**: Reliable entry/exit counting requires the camera view to show a reasonably clear doorway or threshold across which people walk.
- **No Persistent Database**: All analytics, time-series buffers, and event logs live strictly in Python memory and `st.session_state`, resetting on app restart or `Reset Analytics`.
- **Identity Scope**: ByteTrack IDs are temporary session tracking identifiers (`Unique Entry Events`), not biometric or verified real-world identities.
- **Lighting Heuristic**: `LIGHTS ON - ROOM EMPTY` inspects average grayscale intensity inside a configured ROI; ambient daylight or reflections can affect this visual estimate.

