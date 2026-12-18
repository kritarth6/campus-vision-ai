"""YOLOv8 person detection module optimized for CPU and GPU."""

from dataclasses import dataclass
import os
import time
from typing import Tuple

import numpy as np
import torch
from ultralytics import YOLO


@dataclass
class DetectionOutput:
    """Structured person detections for a single frame."""

    xyxy: np.ndarray  # (N, 4)
    xywh: np.ndarray  # (N, 4) center-x, center-y, w, h
    conf: np.ndarray  # (N,)
    cls: np.ndarray  # (N,)
    latency_ms: float


class PersonDetector:
    """
    Lightweight YOLOv8 person-only detector.

    The underlying model weights are loaded once and reused across frames.
    Low-confidence detections down to `track_low_thresh` are preserved so
    ByteTrack can perform two-stage association during brief occlusions.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        person_class_id: int = 0,
        confidence_threshold: float = 0.45,
        track_low_thresh: float = 0.10,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: str = "auto",
    ) -> None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(base_dir, model_path)
        self.model_path = candidate if os.path.exists(candidate) else model_path

        self.person_class_id = int(person_class_id)
        self.confidence_threshold = float(confidence_threshold)
        self.track_low_thresh = float(track_low_thresh)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.device = self._resolve_device(device)

        self._model = YOLO(self.model_path)
        self._warmed_up = False

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return device

    def update_config(
        self,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
    ) -> None:
        """Update detection confidence / IoU thresholds without reloading model."""
        if confidence_threshold is not None:
            self.confidence_threshold = max(0.05, min(0.95, float(confidence_threshold)))
        if iou_threshold is not None:
            self.iou_threshold = max(0.1, min(0.95, float(iou_threshold)))

    def detect(self, frame: np.ndarray) -> DetectionOutput:
        """Run person-only YOLOv8 inference on a BGR frame."""
        if frame is None or frame.size == 0:
            empty4 = np.zeros((0, 4), dtype=np.float32)
            empty1 = np.zeros((0,), dtype=np.float32)
            return DetectionOutput(empty4, empty4, empty1, empty1, 0.0)

        # Pass lower bound so ByteTrack second-stage matching can recover occluded tracks.
        yolo_conf = min(self.confidence_threshold, max(0.08, self.track_low_thresh))

        t0 = time.perf_counter()
        results = self._model.predict(
            source=frame,
            classes=[self.person_class_id],
            conf=yolo_conf,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._warmed_up = True

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            empty4 = np.zeros((0, 4), dtype=np.float32)
            empty1 = np.zeros((0,), dtype=np.float32)
            return DetectionOutput(empty4, empty4, empty1, empty1, round(latency_ms, 2))

        boxes = results[0].boxes.cpu().numpy()
        xyxy = boxes.xyxy.astype(np.float32)
        xywh = boxes.xywh.astype(np.float32)
        conf = boxes.conf.astype(np.float32)
        cls = boxes.cls.astype(np.float32)

        return DetectionOutput(
            xyxy=xyxy,
            xywh=xywh,
            conf=conf,
            cls=cls,
            latency_ms=round(latency_ms, 2),
        )

