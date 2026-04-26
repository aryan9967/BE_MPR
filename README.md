# Smart Traffic Controller

An AI-powered traffic signal management system that uses YOLOv8 object detection to count vehicles in real time and dynamically adjust signal timings. Features emergency vehicle detection, anti-starvation scheduling, priority modes, and a live analytics dashboard built with Streamlit.

## Features

- **Real-time vehicle detection** via YOLOv8 (falls back to background subtraction if unavailable)
- **Dynamic green-time allocation** based on vehicle count or wait time
- **Emergency vehicle override** — detects red-colored vehicles and gives instant priority
- **Anti-starvation algorithm** — prevents low-traffic lanes from being skipped indefinitely
- **Live analytics** — charts, priority radar, historical patterns, and predictions
- **4-direction intersection** support (North, South, East, West)

## Project Structure

```
major_project/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── yolov8n.pt              # YOLOv8 nano model weights (auto-downloaded if missing)
├── videos/
│   ├── north.mp4
│   ├── east.mp4
│   ├── east1.mp4
│   └── west.mp4
└── traffic_model.pkl       # Auto-generated historical data (created at runtime)
```

## Setup & Installation

### Prerequisites

- Python 3.9 or higher
- pip

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd major_project
```

### 2. Create a virtual environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `ultralytics` will automatically download `yolov8n.pt` on first run if the file is not present.

### 4. Add video files

Place your traffic video files in the `videos/` directory:

```
videos/north.mp4
videos/east.mp4
videos/east1.mp4
videos/west.mp4
```

The app will display a blank feed for any missing video file and still function normally.

### 5. Run the application

```bash
streamlit run app.py
```

The dashboard will open automatically at `http://localhost:8501`.

## Usage

1. Open the app in your browser.
2. Click **Start** in the sidebar to begin signal control and detection.
3. Use the sidebar controls to configure:
   - **Priority Mode** — Vehicle Count or Wait Time
   - **Anti-Starvation** thresholds
   - **Signal Timing** (min/max/base green durations)
   - **Detection confidence** threshold (YOLO only)
4. Monitor live feeds, analytics, and starvation status in the main panel.

## Deactivating the virtual environment

When done, deactivate the venv:

```bash
deactivate
```
