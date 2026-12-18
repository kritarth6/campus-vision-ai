"""Thread-safe video source manager for Webcam, Uploaded Video, and RTSP streams."""

import os
import queue
import threading
import time
from typing import Optional, Tuple, Union

import cv2
import numpy as np


class CameraManager:
    """
    Manages video ingestion across Webcam, uploaded video files, and RTSP streams.

    - Live streams (Webcam / RTSP) use a background reader thread and a bounded
      queue (maxsize=2) that discards stale frames to keep latency low.
    - Uploaded videos are streamed sequentially frame-by-frame to simulate live
      playback without loading the video into memory.
    """

    SOURCE_WEBCAM = "Webcam"
    SOURCE_UPLOAD = "Upload Video"
    SOURCE_RTSP = "RTSP Stream"

    def __init__(
        self,
        reconnect_attempts: int = 5,
        reconnect_delay_sec: float = 2.0,
        queue_size: int = 2,
    ) -> None:
        self.reconnect_attempts = max(1, int(reconnect_attempts))
        self.reconnect_delay_sec = max(0.5, float(reconnect_delay_sec))
        self.queue_size = max(1, int(queue_size))

        self._cap: Optional[cv2.VideoCapture] = None
        self._source_type: str = self.SOURCE_WEBCAM
        self._source_value: Union[int, str] = 0
        self._loop_video: bool = False

        self._status: str = "Disconnected"
        self._last_error: str = ""
        self._source_fps: float = 30.0
        self._is_live_stream: bool = True

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._reader_thread: Optional[threading.Thread] = None
        self._frame_queue: queue.Queue = queue.Queue(maxsize=self.queue_size)

        self._video_start_wall: Optional[float] = None
        self._video_frame_idx: int = 0

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    @property
    def source_fps(self) -> float:
        with self._lock:
            return self._source_fps

    def _set_status(self, status: str, error: str = "") -> None:
        with self._lock:
            self._status = status
            self._last_error = error

    def _open_capture(
        self, source_type: str, source_value: Union[int, str]
    ) -> Optional[cv2.VideoCapture]:
        """Open OpenCV VideoCapture with appropriate backend options."""
        cap: Optional[cv2.VideoCapture] = None
        if source_type == self.SOURCE_WEBCAM:
            idx = int(source_value)
            # Try DirectShow first on Windows for fast webcam initialization, then fallback.
            if os.name == "nt":
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(idx)
            else:
                cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        elif source_type == self.SOURCE_RTSP:
            url = str(source_value).strip()
            if not url:
                return None
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(url)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            path = str(source_value)
            if not path or not os.path.exists(path):
                return None
            cap = cv2.VideoCapture(path)

        if cap is not None and cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 1.0 or fps > 120.0:
                fps = 25.0
            with self._lock:
                self._source_fps = fps
            return cap

        if cap is not None:
            cap.release()
        return None

    def start(
        self,
        source_type: str,
        source_value: Union[int, str],
        loop_video: bool = False,
    ) -> Tuple[bool, str]:
        """Open the video source and start capturing frames."""
        self.stop()

        self._source_type = source_type
        self._source_value = source_value
        self._loop_video = bool(loop_video)
        self._is_live_stream = source_type in (self.SOURCE_WEBCAM, self.SOURCE_RTSP)
        self._set_status("Connecting...")

        cap = self._open_capture(source_type, source_value)
        if cap is None:
            msg = (
                f"Unable to open {source_type}: {source_value}"
                if source_type != self.SOURCE_WEBCAM
                else f"Unable to open Webcam (index {source_value})."
            )
            self._set_status("Error", msg)
            return False, msg

        self._cap = cap
        self._stop_event.clear()
        self._pause_event.clear()
        self._clear_queue()
        self._video_start_wall = None
        self._video_frame_idx = 0
        self._set_status("Connected")

        if self._is_live_stream:
            self._reader_thread = threading.Thread(
                target=self._live_reader_loop,
                name="CampusVision-LiveCapture",
                daemon=True,
            )
            self._reader_thread.start()

        return True, "Connected"

    def pause(self) -> None:
        """Pause reading/delivering frames without releasing the camera."""
        self._pause_event.set()
        if self.status == "Connected":
            self._set_status("Paused")

    def resume(self) -> None:
        """Resume frame acquisition after pause."""
        self._pause_event.clear()
        self._video_start_wall = time.monotonic() - (
            self._video_frame_idx / max(1.0, self._source_fps)
        )
        if self._cap is not None and self._cap.isOpened():
            self._set_status("Connected")

    def _clear_queue(self) -> None:
        while not self._frame_queue.empty():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

    def _attempt_reconnect(self) -> bool:
        """Try reconnecting to a disconnected live camera or RTSP stream."""
        if not self._is_live_stream:
            return False

        for attempt in range(1, self.reconnect_attempts + 1):
            if self._stop_event.is_set():
                return False
            self._set_status(
                "Reconnecting...",
                f"Reconnect attempt {attempt}/{self.reconnect_attempts}",
            )
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

            time.sleep(self.reconnect_delay_sec)
            if self._stop_event.is_set():
                return False

            new_cap = self._open_capture(self._source_type, self._source_value)
            if new_cap is not None:
                self._cap = new_cap
                self._set_status("Connected")
                return True

        self._set_status(
            "Disconnected",
            f"Camera lost after {self.reconnect_attempts} reconnection attempts.",
        )
        return False

    def _live_reader_loop(self) -> None:
        """Background thread continuously draining live stream into bounded queue."""
        consecutive_failures = 0
        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                time.sleep(0.05)
                continue

            cap = self._cap
            if cap is None or not cap.isOpened():
                if not self._attempt_reconnect():
                    break
                consecutive_failures = 0
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    if not self._attempt_reconnect():
                        break
                    consecutive_failures = 0
                else:
                    time.sleep(0.03)
                continue

            consecutive_failures = 0
            # Keep only freshest frame in bounded queue to eliminate latency build-up.
            if self._frame_queue.full():
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._frame_queue.put_nowait((frame, time.time()))
            except queue.Full:
                pass

    def read_frame(self, timeout_sec: float = 0.2) -> Tuple[bool, Optional[np.ndarray], float]:
        """
        Return (ok, frame, timestamp).

        For live streams, pulls the latest frame from the bounded queue.
        For uploaded files, reads sequentially paced to source FPS.
        """
        if self._stop_event.is_set() or self._pause_event.is_set():
            return False, None, time.time()

        if self._is_live_stream:
            try:
                frame, ts = self._frame_queue.get(timeout=timeout_sec)
                return True, frame, ts
            except queue.Empty:
                return False, None, time.time()

        cap = self._cap
        if cap is None or not cap.isOpened():
            self._set_status("Disconnected", "Video source closed.")
            return False, None, time.time()

        # Simulate live playback: advance smoothly according to elapsed wall time,
        # without ever jumping past critical crossing frames after model warm-up.
        now = time.monotonic()
        if self._video_start_wall is None:
            self._video_start_wall = now
        elapsed = now - self._video_start_wall
        target_idx = int(elapsed * self._source_fps)
        max_step_skip = max(0, int(round(self._source_fps / 10.0)) - 1)
        frames_to_skip = min(max(0, target_idx - self._video_frame_idx), max_step_skip)

        for _ in range(frames_to_skip):
            if not cap.grab():
                break
            self._video_frame_idx += 1

        # Re-anchor clock if processing lagged behind real time so skips stay bounded.
        if (target_idx - self._video_frame_idx) > max_step_skip + 1:
            self._video_start_wall = now - (
                self._video_frame_idx / max(1.0, self._source_fps)
            )

        ok, frame = cap.read()
        if not ok or frame is None:
            if self._loop_video:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._video_start_wall = time.monotonic()
                self._video_frame_idx = 0
                ok, frame = cap.read()
                if ok and frame is not None:
                    self._video_frame_idx += 1
                    return True, frame, time.time()

            self._set_status("Completed", "End of uploaded video reached.")
            return False, None, time.time()

        self._video_frame_idx += 1
        return True, frame, time.time()

    def stop(self) -> None:
        """Stop capture thread and release OpenCV VideoCapture cleanly."""
        self._stop_event.set()
        self._pause_event.clear()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.5)
        self._reader_thread = None

        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

        self._clear_queue()
        self._set_status("Disconnected")

