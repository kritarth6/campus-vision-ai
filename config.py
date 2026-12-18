"""Central configuration for Campus Vision AI."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class AppConfig:
    """Runtime configuration parameters for the video analytics pipeline."""

    # Application branding
    app_name: str = "CAMPUS VISION AI"
    app_subtitle: str = "Real-Time Intelligent Campus Monitoring"

    # Detection (YOLOv8)
    yolo_model_path: str = "yolov8n.pt"
    person_class_id: int = 0
    confidence_threshold: float = 0.40
    iou_threshold: float = 0.45
    inference_imgsz: int = 640
    device: str = "auto"  # "auto", "cpu", "cuda"

    # Video processing & performance
    target_fps: float = 8.0
    max_frame_width: int = 960
    frame_queue_size: int = 2
    reconnect_attempts: int = 5
    reconnect_delay_sec: float = 2.0

    # ByteTrack tracking
    track_high_thresh: float = 0.30
    track_low_thresh: float = 0.10
    new_track_thresh: float = 0.35
    track_buffer: int = 45
    match_thresh: float = 0.80
    track_expiration_sec: float = 6.0
    movement_history_len: int = 45

    # Entry / Exit virtual line (normalized coordinates 0.0 - 1.0)
    line_start: Tuple[float, float] = (0.50, 0.12)
    line_end: Tuple[float, float] = (0.50, 0.88)
    invert_crossing_direction: bool = False
    crossing_point_mode: str = "bottom_center"  # "center" or "bottom_center"
    crossing_deadband_norm: float = 0.012
    crossing_cooldown_sec: float = 2.0
    entry_exit_indicator_sec: float = 2.5

    # Motion detection (OpenCV MOG2 / frame differencing)
    motion_var_threshold: float = 28.0
    motion_min_contour_area: int = 450
    motion_threshold_pct: float = 1.0
    motion_show_boxes: bool = True

    # Frame quality / blur detection (Laplacian variance)
    blur_clear_threshold: float = 110.0
    blur_slightly_threshold: float = 45.0

    # Posture estimation (Seated / Standing / Moving / Unknown)
    pose_enabled: bool = True
    pose_min_visibility: float = 0.45
    pose_moving_speed_norm: float = 0.055  # normalized units/sec
    pose_every_n_frames: int = 1
    pose_max_people_per_frame: int = 8

    # Room occupancy & discrepancy monitoring
    occupancy_discrepancy_threshold: int = 2
    occupancy_discrepancy_hold_sec: float = 3.0

    # Bonus: Lights On But Room Empty
    lighting_enabled: bool = True
    lighting_roi: Tuple[float, float, float, float] = (0.05, 0.05, 0.95, 0.35)
    lighting_brightness_threshold: float = 115.0
    lighting_empty_duration_sec: float = 8.0

    # Analytics & UI history limits (in-memory only)
    max_event_log_entries: int = 250
    max_timeseries_points: int = 300
    timeseries_sample_sec: float = 1.0

    # Video rendering toggles
    draw_motion_regions: bool = True
    draw_lighting_roi: bool = False
    draw_track_trails: bool = True


DEFAULT_CONFIG = AppConfig()

