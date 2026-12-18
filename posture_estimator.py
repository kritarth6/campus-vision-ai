"""Pretrained pose-based posture classification (Seated / Standing / Moving / Unknown)."""

from collections import deque
import math
import os
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from ultralytics import YOLO


# COCO 17-keypoint indices used by YOLOv8-pose
_L_SHOULDER, _R_SHOULDER = 5, 6
_L_HIP, _R_HIP = 11, 12
_L_KNEE, _R_KNEE = 13, 14
_L_ANKLE, _R_ANKLE = 15, 16


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def _joint_angle_deg(
    a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]
) -> float:
    """Compute interior angle ABC in degrees."""
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-5 or n2 < 1e-5:
        return 180.0
    cos_val = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cos_val))


class PostureEstimator:
    """
    Classifies each tracked person as Seated, Standing, Moving, or Unknown
    using temporal track velocity and pretrained YOLOv8n-pose keypoint geometry.
    """

    def __init__(
        self,
        pose_model_path: str = "yolov8n-pose.pt",
        min_visibility: float = 0.45,
        moving_speed_norm: float = 0.055,
        every_n_frames: int = 1,
        device: str = "auto",
    ) -> None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(base_dir, pose_model_path)
        self.pose_model_path = candidate if os.path.exists(candidate) else pose_model_path

        self.min_visibility = float(min_visibility)
        self.moving_speed_norm = float(moving_speed_norm)
        self.every_n_frames = max(1, int(every_n_frames))
        self.device = device

        self._model: Optional[YOLO] = None
        self._resolved_device: str = "cpu"
        self._enabled: bool = True
        self._frame_counter: int = 0
        self._posture_history: Dict[int, Deque[str]] = {}
        self._last_keypoints: Dict[int, np.ndarray] = {}
        self._ensure_model()

    def _ensure_model(self) -> Optional[YOLO]:
        if self._model is None:
            import torch

            resolved = (
                ("cuda" if torch.cuda.is_available() else "cpu")
                if self.device == "auto"
                else self.device
            )
            self._model = YOLO(self.pose_model_path)
            self._resolved_device = resolved
        return self._model

    def configure(
        self,
        enabled: Optional[bool] = None,
        min_visibility: Optional[float] = None,
        moving_speed_norm: Optional[float] = None,
        every_n_frames: Optional[int] = None,
    ) -> None:
        """Update posture estimator settings dynamically."""
        if enabled is not None:
            self._enabled = bool(enabled)
        if min_visibility is not None:
            self.min_visibility = max(0.15, min(0.90, float(min_visibility)))
        if moving_speed_norm is not None:
            self.moving_speed_norm = max(0.01, float(moving_speed_norm))
        if every_n_frames is not None:
            self.every_n_frames = max(1, int(every_n_frames))

    def reset(self) -> None:
        """Clear per-track posture smoothing state."""
        self._frame_counter = 0
        self._posture_history.clear()
        self._last_keypoints.clear()

    def _classify_keypoints(self, kpts: np.ndarray) -> str:
        """
        Classify static posture from COCO (17, 3) keypoints.
        Returns 'Seated', 'Standing', or 'Unknown' when evidence is insufficient.
        """
        vis = self.min_visibility

        shoulders = [
            kpts[idx][:2] for idx in (_L_SHOULDER, _R_SHOULDER) if kpts[idx][2] >= vis
        ]
        hips = [kpts[idx][:2] for idx in (_L_HIP, _R_HIP) if kpts[idx][2] >= vis]
        knees = [kpts[idx][:2] for idx in (_L_KNEE, _R_KNEE) if kpts[idx][2] >= vis]

        # Require torso and knee visibility; otherwise avoid guessing.
        if not shoulders or not hips or not knees:
            return "Unknown"

        shoulder_y = float(np.mean([p[1] for p in shoulders]))
        hip_y = float(np.mean([p[1] for p in hips]))
        knee_y = float(np.mean([p[1] for p in knees]))

        torso_h = hip_y - shoulder_y
        if torso_h < 12.0:
            return "Unknown"

        # Check knee flexion angle on whichever side(s) have hip + knee + ankle visible.
        knee_angles: List[float] = []
        for h_idx, k_idx, a_idx in (
            (_L_HIP, _L_KNEE, _L_ANKLE),
            (_R_HIP, _R_KNEE, _R_ANKLE),
        ):
            if (
                kpts[h_idx][2] >= vis
                and kpts[k_idx][2] >= vis
                and kpts[a_idx][2] >= vis
            ):
                ang = _joint_angle_deg(
                    tuple(kpts[h_idx][:2]),
                    tuple(kpts[k_idx][:2]),
                    tuple(kpts[a_idx][:2]),
                )
                knee_angles.append(ang)

        thigh_ratio = (knee_y - hip_y) / torso_h

        if knee_angles:
            min_angle = min(knee_angles)
            if min_angle <= 130.0 or thigh_ratio < 0.42:
                return "Seated"
            if min_angle >= 148.0 and thigh_ratio >= 0.48:
                return "Standing"
            return "Unknown"

        # No ankles visible: use conservative thigh-to-torso vertical drop ratio.
        if thigh_ratio < 0.38:
            return "Seated"
        if thigh_ratio >= 0.62:
            return "Standing"
        return "Unknown"

    def estimate(
        self, frame: np.ndarray, tracked_people: list
    ) -> Dict[int, np.ndarray]:
        """
        Estimate posture for each TrackedPerson in `tracked_people`, mutating
        each track's `.posture` attribute and returning matched keypoints by track_id.
        """
        if not self._enabled or not tracked_people:
            for trk in tracked_people:
                trk.posture = "Unknown"
            return {}

        self._frame_counter += 1
        matched_kpts: Dict[int, np.ndarray] = {}

        run_pose_model = (self._frame_counter % self.every_n_frames == 1) or (
            self.every_n_frames == 1
        )

        pose_boxes: List[Tuple[float, float, float, float]] = []
        pose_kpts: List[np.ndarray] = []

        if run_pose_model and frame is not None and frame.size > 0:
            model = self._ensure_model()
            results = model.predict(
                source=frame,
                conf=0.35,
                imgsz=480,
                device=self._resolved_device,
                verbose=False,
            )
            if (
                results
                and results[0].boxes is not None
                and results[0].keypoints is not None
                and len(results[0].boxes) > 0
            ):
                boxes_np = results[0].boxes.xyxy.cpu().numpy()
                kpts_np = results[0].keypoints.data.cpu().numpy()  # (N, 17, 3)
                for b, k in zip(boxes_np, kpts_np):
                    pose_boxes.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
                    pose_kpts.append(k)

        active_ids = set()
        for trk in tracked_people:
            tid = trk.track_id
            active_ids.add(tid)

            # Temporal movement overrides static seated/standing classification.
            if trk.speed_norm_per_sec >= self.moving_speed_norm:
                raw_posture = "Moving"
            elif pose_boxes:
                best_iou = 0.0
                best_idx = -1
                for idx, pb in enumerate(pose_boxes):
                    iou = _bbox_iou(trk.bbox, pb)
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = idx

                if best_idx >= 0 and best_iou >= 0.30:
                    kpts = pose_kpts[best_idx]
                    self._last_keypoints[tid] = kpts
                    matched_kpts[tid] = kpts
                    raw_posture = self._classify_keypoints(kpts)
                else:
                    raw_posture = "Unknown"
            else:
                # Re-use cached posture on skipped pose frames if available.
                hist = self._posture_history.get(tid)
                raw_posture = hist[-1] if hist else "Unknown"
                if tid in self._last_keypoints:
                    matched_kpts[tid] = self._last_keypoints[tid]

            hist = self._posture_history.setdefault(tid, deque(maxlen=5))
            hist.append(raw_posture)

            # Majority vote over recent frames (preferring Moving immediately if active).
            if raw_posture == "Moving":
                trk.posture = "Moving"
            else:
                counts: Dict[str, int] = {}
                for item in hist:
                    counts[item] = counts.get(item, 0) + 1
                trk.posture = max(counts.items(), key=lambda kv: kv[1])[0]

        # Clean up posture state for tracks no longer active.
        for tid in list(self._posture_history.keys()):
            if tid not in active_ids:
                del self._posture_history[tid]
                self._last_keypoints.pop(tid, None)

        return matched_kpts

