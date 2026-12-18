# CAMPUS VISION AI
**Intelligent Real-Time CCTV Monitoring for Smart Campuses**

Campus Vision AI is a real-time computer vision analytics application that transforms an ordinary laptop webcam, uploaded video footage, or RTSP CCTV feed into an intelligent room-monitoring system. Built with Python, OpenCV, Ultralytics YOLOv8, ByteTrack, YOLOv8-Pose, Plotly, and Streamlit, every metric and chart is generated live from actual video frames with zero external databases or simulated data.

---

## Problem Statement

Conventional campus CCTV cameras passively record video without understanding room utilization, doorway flow, or feed health. Campus Vision AI provides real-time, automated situational awareness—counting entries and exits across a virtual doorway, estimating room occupancy, classifying posture, detecting motion, flagging blurry feeds, and spotting potentially wasted lighting when a room is empty.

---

## Key Features

- **Multi-Source Video Ingestion**: Supports Laptop Webcam (`VideoCapture(0)`), Uploaded Video (`MP4`, `AVI`, `MOV`) streamed frame-by-frame to simulate live playback, and RTSP CCTV streams with automatic reconnection attempts.
- **YOLOv8 Person Detection**: Lightweight `yolov8n.pt` person-only inference (`class=0`), cached in session memory, supporting CPU and CUDA GPU automatically.
- **ByteTrack Multi-Person Tracking**: Persistent short-term tracking IDs, bounding boxes, center trajectories, movement speed, and automatic expiration of lost tracks.
- **Virtual-Line Entry & Exit Detection**: Configurable normalized doorway line with directional inward/outward arrow, hysteresis deadband, crossing cooldown, and `ENTRY DETECTED` (green) / `EXIT DETECTED` (red) indicators.
- **In-Memory Live Attendance Analytics**: Currently Present (non-negative), Total Entries, Total Exits, Unique Entry Events (unique tracked session IDs), Currently Visible People, and Total People Detected.
- **Motion Detection**: OpenCV MOG2 background subtraction with shadow filtering, contour noise suppression, motion regions, and live motion percentage.
- **Frame Quality & Blur Detection**: OpenCV Laplacian variance scoring (`CLEAR`, `SLIGHTLY BLURRY`, `BLURRY - FLAG FOR REVIEW`) with quality warning counter while continuing inference.
- **Posture Classification**: Pretrained `yolov8n-pose.pt` keypoints + track velocity classifying `Seated`, `Standing`, `Moving`, or `Unknown` when occluded/uncertain.
- **Room Occupancy & Discrepancy Warning**: Displays `ROOM OCCUPIED` / `ROOM EMPTY` and flags significant divergence between entry/exit occupancy and visible tracked people without silently altering counts.
- **Bonus Lighting Heuristic**: Configurable ceiling/room ROI brightness monitor triggering `LIGHTS ON - ROOM EMPTY` when the room stays illuminated at zero occupancy.
- **Enterprise SaaS Dashboard**: Clean white/navy/blue Streamlit UI with live charts, event log, and zero-database in-memory operation.

---

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full pipeline diagram and module responsibilities, and [docs/TECHNICAL_ANSWERS.md](docs/TECHNICAL_ANSWERS.md) for scalability, tracking continuity, and frame-quality design answers.

---

## Technology Stack

- **Language**: Python 3.10+
- **Vision & Tracking**: OpenCV, Ultralytics YOLOv8 (`yolov8n.pt`), ByteTrack, YOLOv8-Pose (`yolov8n-pose.pt`)
- **Data & Visualization**: NumPy, Pandas, Plotly
- **UI**: Streamlit (`@st.fragment` non-blocking live refresh)
- **Storage**: Strictly in-memory Python variables, collections, and `st.session_state` (no SQL/NoSQL database)

---

## Installation

1. Clone or open the `campus-vision-ai` project directory:
   ```bash
   cd campus-vision-ai
   ```
2. (Recommended) Create and activate a Python virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   > **Note**: Pretrained `yolov8n.pt` and `yolov8n-pose.pt` weights download automatically on first run if not already present in the project root. No database setup, API keys, or paid services are required.

---

## Running the Application

```bash
streamlit run app.py
```

Run the automated test suite:
```bash
pytest -v
```

---

## Input Setup Guides

### 1. Webcam Setup
1. In the sidebar under **Video Source Controls**, choose **Webcam**.
2. Keep **Webcam Device Index** at `0` (or select `1`/`2` for external USB cameras).
3. Click **Start**. Position the camera so a doorway or walking threshold crosses the blue virtual line.

### 2. Uploaded Video Setup
1. Choose **Upload Video** in the sidebar.
2. Upload an `.mp4`, `.avi`, or `.mov` file.
3. Optionally enable **Loop Uploaded Video**, then click **Start**. Frames are read and paced sequentially to simulate live playback without loading the full video into memory.

### 3. RTSP Stream Setup
1. Choose **RTSP Stream** in the sidebar.
2. Enter your camera URL (e.g., `rtsp://username:password@192.168.1.50:554/stream1`).
3. Click **Start**. If the network stream drops momentarily, Campus Vision AI automatically attempts reconnection before marking the feed disconnected.

---

## Dashboard Guide

- **Dashboard**: Executive KPI cards (`Currently Present`, `Total Entries`, `Total Exits`, `Unique Entry Events`, `Processing FPS`, `Camera Status`), Live Video stream, Room Intelligence, Camera Health, compact Plotly trends, and recent Events.
- **Live Monitoring**: Focused video preview, Room Intelligence, Camera Health, and a live table of currently tracked people (`ID`, `Confidence`, `Posture`, `BBox`).
- **Analytics**: Full-width interactive Plotly charts (Entry vs Exit summary, Occupancy trend, Posture distribution, Activity over time).
- **Event Log**: Filterable session log of crossings, blur warnings, occupancy discrepancies, and lighting alerts.
- **Settings**: Live tuning of YOLO confidence, target FPS, virtual doorway line coordinates/presets/direction, motion & blur thresholds, posture toggle, and lighting ROI.

---

## Troubleshooting

- **Webcam fails to open**: Close other apps using the camera (Zoom, Teams, browser tabs) and verify Windows camera privacy permissions.
- **People not counted when crossing**: Open **Settings** and align the virtual doorway line across the visible threshold; check the green `INWARD` arrow on the video and toggle **Invert Inward Crossing Direction** if Entry/Exit are swapped.
- **Low FPS on laptop CPU**: Lower **Target Processing FPS** to `5–7` or set **Run Pose Model Every N Frames** to `2` or `3` in **Settings**.
- **Windows Application Control DLL error on PyTorch**: Ensure `torch>=2.6.0,<2.16.0` is installed as specified in `requirements.txt`.

---

## Limitations

- **Doorway Visibility Required**: Accurate entry/exit counting requires a reasonably visible doorway or transition zone across the virtual line.
- **Session-Scoped IDs**: ByteTrack IDs are temporary tracking identifiers (`Unique Entry Events`), not permanent biometric identities; long occlusions or leaving/re-entering the frame may assign a new ID.
- **Lighting Heuristic Sensitivity**: `LIGHTS ON - ROOM EMPTY` estimates illumination from ROI pixel brightness; sunlight through windows or reflections can trigger false positives.
- **Pose Occlusion**: Seated people behind desks whose hips/knees are hidden are intentionally classified as `Unknown` rather than guessed.

---

## Future Improvements

- Appearance-based Re-Identification (Re-ID) embeddings to improve identity persistence across longer occlusions.
- Multi-camera RTSP worker architecture with GPU batch inference and message queues for campus-wide deployment.
- Polygon zone support (dwell-time zones and multi-doorway lines).
- Optional export of anonymized session summaries to CSV/JSON.

