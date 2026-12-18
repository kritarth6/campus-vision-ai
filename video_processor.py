"""Threaded real-time computer vision processing pipeline for Campus Vision AI."""

from collections import deque
import math
import threading
import time
from typing import Deque, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from alert_manager import AlertManager, LightingStatus
from analytics_engine import AnalyticsEngine, AnalyticsSnapshot
from camera_manager import CameraManager
from config import AppConfig
from detector import PersonDetector
from entry_exit import EntryExitDetector
from frame_quality import FrameQualityMonitor, FrameQualityResult
from motion_detector import MotionDetector, MotionResult
from posture_estimator import PostureEstimator
from tracker import PersonTracker, TrackedPerson
from utils import (
    compute_bbox_bottom_center,
    compute_bbox_center,
    denormalize_point,
    get_process_resource_usage,
    resize_frame_keep_aspect,
)


class VideoProcessor:
    """
    Coordinates video capture, YOLOv8 person detection, ByteTrack tracking,
    virtual-line entry/exit counting, motion, blur quality, posture, and alerts.
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()

        self.camera = CameraManager(
            reconnect_attempts=self.config.reconnect_attempts,
            reconnect_delay_sec=self.config.reconnect_delay_sec,
            queue_size=self.config.frame_queue_size,
        )
        self.detector = PersonDetector(
            model_path=self.config.yolo_model_path,
            person_class_id=self.config.person_class_id,
            confidence_threshold=self.config.confidence_threshold,
            track_low_thresh=self.config.track_low_thresh,
            iou_threshold=self.config.iou_threshold,
            imgsz=self.config.inference_imgsz,
            device=self.config.device,
        )
        self.tracker = PersonTracker(
            track_high_thresh=self.config.track_high_thresh,
            track_low_thresh=self.config.track_low_thresh,
            new_track_thresh=self.config.new_track_thresh,
            track_buffer=self.config.track_buffer,
            match_thresh=self.config.match_thresh,
            track_expiration_sec=self.config.track_expiration_sec,
            movement_history_len=self.config.movement_history_len,
        )
        self.entry_exit = EntryExitDetector(
            line_start=self.config.line_start,
            line_end=self.config.line_end,
            invert_direction=self.config.invert_crossing_direction,
            point_mode=self.config.crossing_point_mode,
            deadband_norm=self.config.crossing_deadband_norm,
            cooldown_sec=self.config.crossing_cooldown_sec,
        )
        self.motion_detector = MotionDetector(
            var_threshold=self.config.motion_var_threshold,
            min_contour_area=self.config.motion_min_contour_area,
            motion_threshold_pct=self.config.motion_threshold_pct,
        )
        self.quality_monitor = FrameQualityMonitor(
            clear_threshold=self.config.blur_clear_threshold,
            slightly_threshold=self.config.blur_slightly_threshold,
        )
        self.posture_estimator = PostureEstimator(
            pose_model_path="yolov8n-pose.pt",
            min_visibility=self.config.pose_min_visibility,
            moving_speed_norm=self.config.pose_moving_speed_norm,
            every_n_frames=self.config.pose_every_n_frames,
            device=self.config.device,
        )
        self.analytics = AnalyticsEngine(
            max_timeseries_points=self.config.max_timeseries_points,
            timeseries_sample_sec=self.config.timeseries_sample_sec,
        )
        self.alerts = AlertManager(
            max_events=self.config.max_event_log_entries,
            lighting_enabled=self.config.lighting_enabled,
            lighting_roi=self.config.lighting_roi,
            lighting_brightness_threshold=self.config.lighting_brightness_threshold,
            lighting_empty_duration_sec=self.config.lighting_empty_duration_sec,
            occupancy_discrepancy_threshold=self.config.occupancy_discrepancy_threshold,
            occupancy_discrepancy_hold_sec=self.config.occupancy_discrepancy_hold_sec,
            indicator_duration_sec=self.config.entry_exit_indicator_sec,
        )

        self._pipeline_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        self._is_running: bool = False
        self._is_paused: bool = False
        self._source_type: str = CameraManager.SOURCE_WEBCAM
        self._frame_timestamps: Deque[float] = deque(maxlen=15)

        # Latest UI snapshot fields
        self._latest_frame_rgb: Optional[np.ndarray] = None
        self._latest_motion = MotionResult(False, 0.0, [], "No Motion")
        self._latest_quality = FrameQualityResult(
            0.0, FrameQualityMonitor.STATUS_CLEAR, False, "Awaiting stream.", 0
        )
        self._latest_lighting = LightingStatus(
            self.config.lighting_enabled, 0.0, False, False, 0.0, (0, 0, 1, 1)
        )
        self._latest_discrepancy: Tuple[bool, str] = (False, "")
        self._latest_tracks: List[dict] = []
        self._latest_fps: float = 0.0
        self._latest_latency_ms: float = 0.0
        self._last_cam_status_logged: str = ""

    def apply_settings(self, **kwargs) -> None:
        """Apply live configuration changes safely without resetting active tracking."""
        with self._pipeline_lock:
            for k, v in kwargs.items():
                if hasattr(self.config, k):
                    setattr(self.config, k, v)

            self.detector.update_config(
                confidence_threshold=self.config.confidence_threshold,
                iou_threshold=self.config.iou_threshold,
            )
            self.tracker.update_thresholds(
                track_high_thresh=min(0.35, self.config.confidence_threshold * 0.85)
            )
            self.entry_exit.configure(
                line_start=self.config.line_start,
                line_end=self.config.line_end,
                invert_direction=self.config.invert_crossing_direction,
                point_mode=self.config.crossing_point_mode,
                cooldown_sec=self.config.crossing_cooldown_sec,
            )
            self.motion_detector.update_thresholds(
                var_threshold=self.config.motion_var_threshold,
                min_contour_area=self.config.motion_min_contour_area,
                motion_threshold_pct=self.config.motion_threshold_pct,
            )
            self.quality_monitor.update_thresholds(
                clear_threshold=self.config.blur_clear_threshold,
                slightly_threshold=self.config.blur_slightly_threshold,
            )
            self.posture_estimator.configure(
                enabled=self.config.pose_enabled,
                moving_speed_norm=self.config.pose_moving_speed_norm,
                every_n_frames=self.config.pose_every_n_frames,
            )
            self.alerts.configure(
                lighting_enabled=self.config.lighting_enabled,
                lighting_roi=self.config.lighting_roi,
                lighting_brightness_threshold=self.config.lighting_brightness_threshold,
                lighting_empty_duration_sec=self.config.lighting_empty_duration_sec,
                occupancy_discrepancy_threshold=self.config.occupancy_discrepancy_threshold,
            )

    def start(
        self,
        source_type: str,
        source_value: Union[int, str],
        loop_video: bool = False,
    ) -> Tuple[bool, str]:
        """Connect video source and start real-time background processing."""
        self.stop()
        self._source_type = source_type

        with self._pipeline_lock:
            # Clear transient per-stream tracker & motion background while preserving session analytics unless reset.
            self.tracker.reset()
            self.entry_exit.reset()
            self.motion_detector.reset()
            self.posture_estimator.reset()

        ok, msg = self.camera.start(source_type, source_value, loop_video=loop_video)
        if not ok:
            self.alerts.log_event("CAMERA", msg, status="WARNING")
            return False, msg

        self._stop_event.clear()
        self._is_running = True
        self._is_paused = False
        self._frame_timestamps.clear()
        self._last_cam_status_logged = "Connected"
        self.alerts.log_event(
            "CAMERA",
            f"Stream started ({source_type}).",
            status="INFO",
        )

        self._worker_thread = threading.Thread(
            target=self._processing_loop,
            name="CampusVision-Processor",
            daemon=True,
        )
        self._worker_thread.start()
        return True, "Started"

    def pause(self) -> None:
        """Pause processing without dropping analytics or camera connection."""
        self._is_paused = True
        self.camera.pause()
        self.alerts.log_event("CAMERA", "Stream paused.", status="INFO")

    def resume(self) -> None:
        """Resume paused video processing."""
        self._is_paused = False
        self.camera.resume()
        self.alerts.log_event("CAMERA", "Stream resumed.", status="INFO")

    def stop(self) -> None:
        """Stop background processing and release video resources."""
        self._stop_event.set()
        self._is_running = False
        self._is_paused = False

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        self._worker_thread = None

        self.camera.stop()
        with self._state_lock:
            self._latest_fps = 0.0

    def reset_analytics(self) -> None:
        """Reset all attendance counters, tracking history, quality warnings, and logs."""
        with self._pipeline_lock:
            self.tracker.reset()
            self.entry_exit.reset()
            self.motion_detector.reset()
            self.quality_monitor.reset()
            self.posture_estimator.reset()
            self.analytics.reset()
            self.alerts.reset()

        with self._state_lock:
            self._latest_motion = MotionResult(False, 0.0, [], "No Motion")
            self._latest_quality = FrameQualityResult(
                0.0, FrameQualityMonitor.STATUS_CLEAR, False, "Analytics reset.", 0
            )
            self._latest_lighting = LightingStatus(
                self.config.lighting_enabled, 0.0, False, False, 0.0, (0, 0, 1, 1)
            )
            self._latest_discrepancy = (False, "")
            self._latest_tracks = []
            self._frame_timestamps.clear()

    def _annotate_frame(
        self,
        frame: np.ndarray,
        tracked_people: List[TrackedPerson],
        motion: MotionResult,
        quality: FrameQualityResult,
        lighting: LightingStatus,
        indicators: Dict[str, bool],
    ) -> np.ndarray:
        """Draw bounding boxes, tracking IDs, posture, doorway line, and status overlays."""
        canvas = frame.copy()
        h, w = canvas.shape[:2]

        # 1. Optional motion bounding boxes
        if self.config.draw_motion_regions and motion.motion_regions:
            for mx1, my1, mx2, my2 in motion.motion_regions:
                cv2.rectangle(canvas, (mx1, my1), (mx2, my2), (255, 190, 40), 1)

        # 2. Optional lighting ROI
        if self.config.draw_lighting_roi and lighting.enabled:
            lx1, ly1, lx2, ly2 = lighting.roi_pixels
            l_color = (0, 165, 255) if lighting.lights_on_empty_alert else (180, 180, 180)
            cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), l_color, 1)
            cv2.putText(
                canvas,
                f"Light ROI: {lighting.avg_brightness:.0f}",
                (lx1 + 6, max(18, ly1 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                l_color,
                1,
                cv2.LINE_AA,
            )

        # 3. Virtual Entry/Exit doorway line + directional arrow
        p1 = denormalize_point(self.entry_exit.line_start, w, h)
        p2 = denormalize_point(self.entry_exit.line_end, w, h)
        line_color = (235, 99, 37)  # BGR royal blue (#2563EB)
        cv2.line(canvas, p1, p2, line_color, 3, cv2.LINE_AA)
        cv2.circle(canvas, p1, 5, (255, 255, 255), -1)
        cv2.circle(canvas, p2, 5, (255, 255, 255), -1)

        mid_x = int((p1[0] + p2[0]) * 0.5)
        mid_y = int((p1[1] + p2[1]) * 0.5)
        nx, ny = self.entry_exit.get_inward_unit_normal()
        arrow_end = (int(mid_x + nx * 36), int(mid_y + ny * 36))
        cv2.arrowedLine(canvas, (mid_x, mid_y), arrow_end, (34, 197, 94), 2, tipLength=0.35)
        cv2.putText(
            canvas,
            "DOORWAY LINE (INWARD)",
            (max(8, mid_x - 75), max(22, mid_y - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "DOORWAY LINE (INWARD)",
            (max(8, mid_x - 75), max(22, mid_y - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            line_color,
            1,
            cv2.LINE_AA,
        )

        # 4. Tracked people (trails, bboxes, IDs, confidence, posture)
        for trk in tracked_people:
            x1, y1, x2, y2 = [int(round(v)) for v in trk.bbox]
            if self.config.draw_track_trails and len(trk.movement_history) > 1:
                pts = np.array(
                    [[int(round(px)), int(round(py))] for px, py, _ in trk.movement_history],
                    dtype=np.int32,
                )
                cv2.polylines(canvas, [pts], False, (245, 158, 11), 2, cv2.LINE_AA)

            box_color = (235, 99, 37)  # BGR blue
            if trk.posture == "Moving":
                box_color = (16, 185, 129)  # emerald
            elif trk.posture == "Seated":
                box_color = (217, 119, 6)  # amber-ish BGR -> (6, 119, 217)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)

            anchor = (
                compute_bbox_center(trk.bbox)
                if self.entry_exit.point_mode == "center"
                else compute_bbox_bottom_center(trk.bbox)
            )
            cv2.circle(
                canvas,
                (int(round(anchor[0])), int(round(anchor[1]))),
                4,
                (0, 255, 255),
                -1,
            )

            label = f"ID #{trk.track_id} | {trk.conf:.2f} | {trk.posture}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            ly = max(th + 8, y1)
            cv2.rectangle(canvas, (x1, ly - th - 8), (x1 + tw + 10, ly), box_color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 5, ly - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # 5. Live status HUD badges
        y_offset = 28
        if indicators.get("entry_active"):
            cv2.rectangle(canvas, (12, y_offset - 20), (210, y_offset + 8), (22, 163, 74), -1)
            cv2.putText(
                canvas,
                "ENTRY DETECTED",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            y_offset += 34

        if indicators.get("exit_active"):
            cv2.rectangle(canvas, (12, y_offset - 20), (200, y_offset + 8), (38, 38, 220), -1)
            cv2.putText(
                canvas,
                "EXIT DETECTED",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            y_offset += 34

        if quality.is_blurry:
            cv2.rectangle(canvas, (12, y_offset - 20), (310, y_offset + 8), (0, 69, 255), -1)
            cv2.putText(
                canvas,
                "BLURRY - FLAG FOR REVIEW",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return canvas

    def process_single_frame(self, frame: np.ndarray, timestamp: float) -> dict:
        """
        Run the complete analytics pipeline synchronously on one BGR frame.
        Returns summary dictionary (also updates internal snapshot state).
        """
        resized = resize_frame_keep_aspect(frame, self.config.max_frame_width)
        h, w = resized.shape[:2]

        with self._pipeline_lock:
            quality = self.quality_monitor.evaluate(resized)
            if quality.is_blurry:
                self.alerts.record_blur_warning(quality.blur_score, timestamp)

            motion = self.motion_detector.detect(resized)
            detections = self.detector.detect(resized)
            tracked_people = self.tracker.update(detections, resized, timestamp)

            # Filter out sub-threshold tracks only for display while keeping ByteTrack continuity.
            visible_tracks = [
                t for t in tracked_people if t.conf >= self.config.confidence_threshold * 0.65
            ]

            self.posture_estimator.estimate(resized, visible_tracks)

            crossing_dicts = [
                {"track_id": t.track_id, "bbox": t.bbox} for t in visible_tracks
            ]
            crossings = self.entry_exit.update(crossing_dicts, w, h, timestamp)
            for ev in crossings:
                self.alerts.record_crossing(ev.event_type, ev.track_id, ev.timestamp)

            track_dicts = [
                {
                    "track_id": t.track_id,
                    "bbox": t.bbox,
                    "conf": t.conf,
                    "posture": t.posture,
                    "status": t.status,
                }
                for t in visible_tracks
            ]
            snap = self.analytics.update(
                active_tracks=track_dicts,
                crossing_events=crossings,
                motion_percentage=motion.motion_percentage,
                blur_score=quality.blur_score,
                timestamp=timestamp,
            )

            lighting = self.alerts.evaluate_lighting(resized, snap.currently_present, timestamp)
            discrepancy = self.alerts.evaluate_occupancy_discrepancy(
                snap.currently_present, snap.currently_visible, timestamp
            )
            indicators = self.alerts.get_active_crossing_indicators(timestamp)

            annotated_bgr = self._annotate_frame(
                resized, visible_tracks, motion, quality, lighting, indicators
            )

        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        now_wall = time.monotonic()
        self._frame_timestamps.append(now_wall)
        fps = 0.0
        if len(self._frame_timestamps) >= 2:
            span = self._frame_timestamps[-1] - self._frame_timestamps[0]
            if span > 1e-4:
                fps = (len(self._frame_timestamps) - 1) / span

        with self._state_lock:
            self._latest_frame_rgb = annotated_rgb
            self._latest_motion = motion
            self._latest_quality = quality
            self._latest_lighting = lighting
            self._latest_discrepancy = discrepancy
            self._latest_tracks = track_dicts
            self._latest_fps = round(fps, 1)
            self._latest_latency_ms = detections.latency_ms

        return {
            "analytics": snap,
            "motion": motion,
            "quality": quality,
            "lighting": lighting,
            "discrepancy": discrepancy,
            "crossings": crossings,
            "tracks": track_dicts,
            "latency_ms": detections.latency_ms,
        }

    def _processing_loop(self) -> None:
        """Background loop sampling frames at configured target FPS."""
        while not self._stop_event.is_set():
            if self._is_paused:
                time.sleep(0.05)
                continue

            loop_start = time.monotonic()
            cam_status = self.camera.status
            if cam_status != self._last_cam_status_logged:
                self._last_cam_status_logged = cam_status
                if cam_status in ("Reconnecting...", "Disconnected", "Error", "Completed"):
                    self.alerts.log_event(
                        "CAMERA",
                        f"Camera status changed to {cam_status}: {self.camera.last_error}",
                        status="WARNING" if cam_status != "Completed" else "INFO",
                    )

            ok, frame, ts = self.camera.read_frame(timeout_sec=0.15)
            if not ok or frame is None:
                if self.camera.status in ("Completed", "Disconnected", "Error"):
                    self._is_running = False
                    break
                continue

            self.process_single_frame(frame, ts)

            target_interval = 1.0 / max(1.0, float(self.config.target_fps))
            elapsed = time.monotonic() - loop_start
            remaining = target_interval - elapsed
            if remaining > 0:
                time.sleep(remaining)

    def get_ui_snapshot(self) -> dict:
        """Return thread-safe snapshot of all live metrics and latest annotated frame."""
        cpu_pct, mem_mb = get_process_resource_usage()
        now_ts = time.time()

        with self._state_lock:
            frame_rgb = self._latest_frame_rgb
            motion = self._latest_motion
            quality = self._latest_quality
            lighting = self._latest_lighting
            discrepancy = self._latest_discrepancy
            tracks = list(self._latest_tracks)
            fps = self._latest_fps
            latency_ms = self._latest_latency_ms

        with self._pipeline_lock:
            analytics_snap: AnalyticsSnapshot = self.analytics.get_snapshot()
            indicators = self.alerts.get_active_crossing_indicators(now_ts)
            events = self.alerts.get_events()

        return {
            "frame_rgb": frame_rgb,
            "camera_status": self.camera.status,
            "camera_error": self.camera.last_error,
            "source_type": self._source_type,
            "analytics": analytics_snap,
            "motion": motion,
            "quality": quality,
            "lighting": lighting,
            "discrepancy_warning": discrepancy,
            "crossing_indicators": indicators,
            "events": events,
            "tracked_people": tracks,
            "fps": fps,
            "inference_latency_ms": latency_ms,
            "device": self.detector.device.upper(),
            "cpu_percent": cpu_pct,
            "memory_mb": mem_mb,
            "is_running": self._is_running,
            "is_paused": self._is_paused,
        }

