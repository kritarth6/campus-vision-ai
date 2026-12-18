"""Frame quality and blur assessment using OpenCV Laplacian variance."""

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class FrameQualityResult:
    """Quality assessment outcome for a single frame."""

    blur_score: float
    status: str  # "CLEAR", "SLIGHTLY BLURRY", "BLURRY - FLAG FOR REVIEW"
    is_blurry: bool
    reliability_note: str
    quality_warning_count: int


class FrameQualityMonitor:
    """Evaluates image sharpness via variance of the Laplacian."""

    STATUS_CLEAR = "CLEAR"
    STATUS_SLIGHT = "SLIGHTLY BLURRY"
    STATUS_BLURRY = "BLURRY - FLAG FOR REVIEW"

    def __init__(
        self,
        clear_threshold: float = 110.0,
        slightly_threshold: float = 45.0,
    ) -> None:
        self.clear_threshold = float(clear_threshold)
        self.slightly_threshold = float(slightly_threshold)
        self.warning_count: int = 0

    def update_thresholds(
        self,
        clear_threshold: Optional[float] = None,
        slightly_threshold: Optional[float] = None,
    ) -> None:
        """Update configurable sharpness thresholds."""
        if clear_threshold is not None:
            self.clear_threshold = max(10.0, float(clear_threshold))
        if slightly_threshold is not None:
            self.slightly_threshold = max(
                1.0, min(float(slightly_threshold), self.clear_threshold - 1.0)
            )

    def reset(self) -> None:
        """Reset accumulated quality warning counter."""
        self.warning_count = 0

    def evaluate(self, frame: np.ndarray) -> FrameQualityResult:
        """Compute Laplacian variance blur score and classify frame quality."""
        if frame is None or frame.size == 0:
            self.warning_count += 1
            return FrameQualityResult(
                blur_score=0.0,
                status=self.STATUS_BLURRY,
                is_blurry=True,
                reliability_note="Empty frame received; detection reliability reduced.",
                quality_warning_count=self.warning_count,
            )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if blur_score >= self.clear_threshold:
            status = self.STATUS_CLEAR
            is_blurry = False
            note = "Frame sharpness nominal."
        elif blur_score >= self.slightly_threshold:
            status = self.STATUS_SLIGHT
            is_blurry = False
            note = "Moderate softness detected; monitoring continues."
        else:
            status = self.STATUS_BLURRY
            is_blurry = True
            self.warning_count += 1
            note = "Blurry feed flagged for review; detection reliability may be reduced."

        return FrameQualityResult(
            blur_score=round(blur_score, 2),
            status=status,
            is_blurry=is_blurry,
            reliability_note=note,
            quality_warning_count=self.warning_count,
        )

