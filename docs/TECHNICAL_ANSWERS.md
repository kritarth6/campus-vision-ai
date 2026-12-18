# Technical Assessment Answers — Campus Vision AI

## Question 1
**How would you scale this from one live camera to 500 cameras streaming at once? Where would it break first?**

Running 500 cameras in a single Streamlit process would break first on CPU/GIL contention, decoded frame memory bandwidth, and single-machine network/RTSP ingestion saturation. To scale to 500 streams, I would decouple ingestion from inference using distributed edge/ingestion workers (e.g., GStreamer or FFmpeg RTSP decoders) that sample frames at 5–10 FPS and publish compact metadata/keyframes onto a partitioned message queue such as Kafka or Redis Streams. Stateless GPU inference workers behind a load balancer would consume frame batches across TensorRT/ONNX-accelerated YOLO and pose models while stateful per-camera trackers and doorway counters run on sharded stream processors with centralized metrics/monitoring (Prometheus/Grafana) and health alerts.

---

## Question 2
**How would you avoid double-counting or losing track of a person if they briefly leave the camera's view?**

Our pipeline pairs YOLOv8 detections with ByteTrack (`track_buffer=45` frames and two-stage high/low confidence matching) so tracks survive short occlusions or missed detections without assigning a new ID. In `EntryExitDetector`, each `track_id` retains its last confirmed side of the virtual doorway line with a spatial hysteresis deadband (`crossing_deadband_norm`) and a per-track crossing cooldown (`crossing_cooldown_sec`) plus a `state_ttl_sec` grace window so brief tracker dropouts or bounding-box jitter near the line do not fire duplicate events. However, ByteTrack relies on motion and IoU rather than appearance Re-ID, so tracking IDs are treated strictly as short-term session identifiers rather than permanent human identities if someone exits the field of view for an extended period.

---

## Question 3
**How would you handle a camera feed that is consistently blurry or poor quality?**

Our `FrameQualityMonitor` evaluates every incoming frame using OpenCV's variance of the Laplacian (`cv2.Laplacian(gray, cv2.CV_64F).var()`) against configurable thresholds to classify feeds as `CLEAR`, `SLIGHTLY BLURRY`, or `BLURRY - FLAG FOR REVIEW`. Rather than halting the pipeline, we continue running detection and tracking while incrementing a quality warning counter, displaying a live banner on the video stream and Camera Health panel, and logging throttled `FRAME_QUALITY` warnings to alert operators that detection confidence and posture reliability may be degraded. If blur persists over a sustained window, automated camera maintenance alerts (lens cleaning, refocus, or bitrate/exposure inspection) would be triggered.

