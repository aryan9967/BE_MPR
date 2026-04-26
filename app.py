import streamlit as st
import cv2
import numpy as np
from datetime import datetime, timedelta
import pandas as pd
import time
from collections import deque
import plotly.graph_objects as go
import plotly.express as px
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import pickle
import os
import math

# YOLO detection
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

# ─────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Smart Traffic Controller",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
# CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Sora:wght@300;600;800&display=swap');

:root {
    --bg: #0b0d12;
    --surface: #13161e;
    --surface2: #1c2030;
    --border: #252a38;
    --green: #00e676;
    --yellow: #ffca28;
    --red: #ff1744;
    --blue: #448aff;
    --purple: #e040fb;
    --text: #e8eaf6;
    --muted: #5c6391;
    --emergency: #ff6d00;
}

html, body, [class*="css"] { font-family: 'Sora', sans-serif; background: var(--bg); color: var(--text); }
.stApp { background: var(--bg); }

.main-header {
    font-family: 'Sora', sans-serif;
    font-weight: 800;
    font-size: 2rem;
    text-align: center;
    letter-spacing: -1px;
    background: linear-gradient(135deg, #00e676 0%, #448aff 50%, #e040fb 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    padding: 0.5rem 0 1.5rem;
}

.emergency-banner {
    background: linear-gradient(90deg, #ff1744 0%, #ff6d00 100%);
    color: white;
    padding: 14px 24px;
    border-radius: 10px;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 1.1rem;
    letter-spacing: 2px;
    text-align: center;
    margin-bottom: 1rem;
    animation: flashBanner 1s infinite;
    box-shadow: 0 0 40px rgba(255,23,68,0.5);
}
@keyframes flashBanner { 0%,100%{opacity:1} 50%{opacity:.7} }

/* Mode badges */
.mode-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 8px;
}
.mode-count { background: rgba(68,138,255,0.2); color: #448aff; border: 1px solid #448aff55; }
.mode-wait  { background: rgba(224,64,251,0.2); color: #e040fb; border: 1px solid #e040fb55; }

/* Starvation Warning */
.starvation-warn {
    background: rgba(255,202,40,0.12);
    border: 1px solid #ffca28;
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 0.75rem;
    color: #ffca28;
    font-family: 'JetBrains Mono', monospace;
    margin-top: 4px;
}

/* Sidebar */
section[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--border); }
section[data-testid="stSidebar"] .stSlider > div { color: var(--text); }

/* Tabs */
.stTabs [data-baseweb="tab"] { background: var(--surface); color: var(--muted); border-radius: 6px 6px 0 0; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }
.stTabs [aria-selected="true"] { background: var(--surface2); color: var(--text) !important; }

/* Override streamlit defaults */
.stMetric { background: var(--surface2) !important; border: 1px solid var(--border) !important; border-radius: 10px !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────
@dataclass
class TrafficData:
    direction: str
    vehicle_count: int
    timestamp: datetime
    wait_time: float
    hour: int
    day_of_week: int
    emergency_detected: bool = False
    priority_score: float = 0.0

@dataclass
class StarvationTracker:
    skipped_cycles: Dict[str, int] = field(default_factory=dict)
    last_green_time: Dict[str, float] = field(default_factory=dict)
    STARVATION_THRESHOLD_CYCLES: int = 3
    STARVATION_WAIT_SECONDS: float = 90.0

    def initialize(self, directions):
        now = time.time()
        for d in directions:
            self.skipped_cycles[d] = 0
            self.last_green_time[d] = now

    def mark_green(self, direction: str):
        self.skipped_cycles[direction] = 0
        self.last_green_time[direction] = time.time()

    def mark_skipped(self, direction: str):
        self.skipped_cycles[direction] += 1

    def is_starving(self, direction: str) -> bool:
        cycles_starving = self.skipped_cycles.get(direction, 0) >= self.STARVATION_THRESHOLD_CYCLES
        time_starving = (time.time() - self.last_green_time.get(direction, time.time())) >= self.STARVATION_WAIT_SECONDS
        return cycles_starving or time_starving

    def starving_seconds(self, direction: str) -> float:
        return time.time() - self.last_green_time.get(direction, time.time())

    def skipped(self, direction: str) -> int:
        return self.skipped_cycles.get(direction, 0)

# ─────────────────────────────────────────
# YOLO Detector
# ─────────────────────────────────────────
class YOLOVehicleDetector:
    def __init__(self, model_size='n', confidence_threshold=0.25):
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.model_size = model_size
        self.vehicle_history = deque(maxlen=5)
        self.emergency_history = deque(maxlen=10)
        self.vehicle_classes = {2:'car', 3:'motorcycle', 5:'bus', 7:'truck'}
        self.emergency_color_lower  = np.array([0, 100, 100])
        self.emergency_color_upper  = np.array([10, 255, 255])
        self.emergency_color_lower2 = np.array([170, 100, 100])
        self.emergency_color_upper2 = np.array([180, 255, 255])
        if YOLO_AVAILABLE:
            try:
                self.model = YOLO(f'yolov8{model_size}.pt')
            except Exception as e:
                self.model = None

    def detect_emergency_vehicle(self, frame, bbox):
        try:
            x1, y1, x2, y2 = bbox
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0: return False
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            m1 = cv2.inRange(hsv, self.emergency_color_lower, self.emergency_color_upper)
            m2 = cv2.inRange(hsv, self.emergency_color_lower2, self.emergency_color_upper2)
            red_pct = (np.sum((m1+m2) > 0) / (m1.size)) * 100
            size_ratio = ((x2-x1)*(y2-y1)) / (frame.shape[0]*frame.shape[1])
            return red_pct > 15 and size_ratio > 0.05
        except:
            return False

    def detect_vehicles(self, frame):
        if frame is None or self.model is None: return 0, [], False
        try:
            results = self.model(frame, conf=self.confidence_threshold, verbose=False)
            detections, vehicle_count, emergency_detected = [], 0, False
            for result in results:
                for box in result.boxes:
                    cid = int(box.cls[0])
                    if cid in self.vehicle_classes:
                        conf = float(box.conf[0])
                        x1,y1,x2,y2 = box.xyxy[0].cpu().numpy()
                        bbox = (int(x1),int(y1),int(x2),int(y2))
                        is_em = self.detect_emergency_vehicle(frame, bbox)
                        if is_em: emergency_detected = True
                        detections.append({'class':self.vehicle_classes[cid],'confidence':conf,'bbox':bbox,'is_emergency':is_em})
                        vehicle_count += 1
            self.vehicle_history.append(vehicle_count)
            self.emergency_history.append(emergency_detected)
            return int(np.median(list(self.vehicle_history))), detections, sum(self.emergency_history) >= 3
        except:
            return 0, [], False

    def draw_detections(self, frame, detections):
        if frame is None: return frame
        out = frame.copy()
        cmap = {'car':(0,230,118),'motorcycle':(255,202,40),'bus':(0,165,255),'truck':(0,0,255)}
        for det in detections:
            x1,y1,x2,y2 = det['bbox']
            vt = det['class']
            c = det['confidence']
            is_em = det.get('is_emergency', False)
            color = (0,0,255) if is_em else cmap.get(vt,(0,255,0))
            thick = 4 if is_em else 2
            cv2.rectangle(out,(x1,y1),(x2,y2),color,thick)
            label = f"{'EMG ' if is_em else ''}{vt} {c:.2f}"
            ls,_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(out,(x1,y1-ls[1]-8),(x1+ls[0],y1),color,-1)
            cv2.putText(out,label,(x1,y1-4),cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),2)
        return out

class BackgroundSubtractionDetector:
    def __init__(self):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500,varThreshold=16,detectShadows=True)
        self.min_area = 1000; self.max_area = 10000
        self.vehicle_history = deque(maxlen=5)
    def detect_vehicles(self, frame):
        if frame is None: return 0, [], False
        fg = self.bg_subtractor.apply(frame, learningRate=0.001)
        _, fg = cv2.threshold(fg, 250, 255, cv2.THRESH_BINARY)
        k = np.ones((5,5),np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k, iterations=2)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=3)
        contours,_ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets, cnt = [], 0
        for c in contours:
            a = cv2.contourArea(c)
            if self.min_area < a < self.max_area:
                x,y,w,h = cv2.boundingRect(c)
                dets.append({'class':'vehicle','confidence':0.5,'bbox':(x,y,x+w,y+h),'is_emergency':False})
                cnt += 1
        self.vehicle_history.append(cnt)
        return int(np.median(list(self.vehicle_history))), dets, False
    def draw_detections(self, frame, dets):
        if frame is None: return frame
        out = frame.copy()
        for d in dets:
            x1,y1,x2,y2 = d['bbox']
            cv2.rectangle(out,(x1,y1),(x2,y2),(0,230,118),2)
        return out

# ─────────────────────────────────────────
# Video Stream Reader
# ─────────────────────────────────────────
class VideoStreamReader:
    def __init__(self, video_path, direction, use_yolo=True, model_size='n'):
        self.video_path = video_path
        self.direction = direction
        self.cap = None
        self.current_frame = None
        self.is_active = False
        self.vehicle_count = 0
        self.detections = []
        self.emergency_detected = False
        self.frame_skip = 2
        self.frame_counter = 0
        if use_yolo and YOLO_AVAILABLE:
            self.detector = YOLOVehicleDetector(model_size=model_size)
            self.detector_type = 'YOLO'
        else:
            self.detector = BackgroundSubtractionDetector()
            self.detector_type = 'BG-Sub'

    def start(self):
        if self.video_path and os.path.exists(self.video_path):
            self.cap = cv2.VideoCapture(self.video_path)
            if self.cap.isOpened():
                self.is_active = True
                return True
        return False

    def read_frame(self):
        if not self.is_active or self.cap is None: return None, 0, False
        ret, frame = self.cap.read()
        if not ret:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
            if not ret: return None, 0, False
        frame = cv2.resize(frame, (640, 480))
        if self.frame_counter % self.frame_skip == 0:
            self.vehicle_count, self.detections, self.emergency_detected = self.detector.detect_vehicles(frame)
        self.frame_counter += 1
        out = self.detector.draw_detections(frame, self.detections)
        self.current_frame = out
        return out, self.vehicle_count, self.emergency_detected

    def get_current_frame_with_signal(self, signal_state, emergency_mode=False):
        if self.current_frame is None:
            frame = np.ones((480,640,3),dtype=np.uint8)*18
            cv2.putText(frame,f"No video: {self.direction}",(140,240),cv2.FONT_HERSHEY_SIMPLEX,1,(80,80,80),2)
        else:
            frame = self.current_frame.copy()
        if self.emergency_detected or emergency_mode:
            cv2.rectangle(frame,(0,0),(640,480),(0,80,255),8)
            cv2.putText(frame,"EMERGENCY VEHICLE",(155,460),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,80,255),3)
        self._draw_signal(frame, signal_state, emergency_mode)
        cv2.putText(frame,f"Vehicles: {self.vehicle_count}",(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,230,118),2)
        cv2.putText(frame,f"{self.direction}",(10,58),cv2.FONT_HERSHEY_SIMPLEX,0.75,(220,220,220),2)
        cv2.putText(frame,f"[{self.detector_type}]",(10,82),cv2.FONT_HERSHEY_SIMPLEX,0.45,(120,120,120),1)
        return frame

    def _draw_signal(self, frame, signal_state, emergency_mode=False):
        sx, sy = frame.shape[1]-52, 18
        bg = (80,0,0) if emergency_mode else (30,30,30)
        cv2.rectangle(frame,(sx-6,sy-6),(sx+38,sy+110),bg,-1)
        cv2.rectangle(frame,(sx-6,sy-6),(sx+38,sy+110),(60,60,60),1)
        rc = (0,0,255) if signal_state=='red' else (40,40,40)
        cv2.circle(frame,(sx+16,sy+16),13,rc,-1)
        yc = (0,220,255) if signal_state=='yellow' else (40,40,40)
        cv2.circle(frame,(sx+16,sy+52),13,yc,-1)
        if emergency_mode and signal_state=='green':
            gc = (0,255,0) if int(time.time()*2)%2==0 else (0,120,0)
        else:
            gc = (0,230,118) if signal_state=='green' else (40,40,40)
        cv2.circle(frame,(sx+16,sy+88),13,gc,-1)

    def stop(self):
        self.is_active = False
        if self.cap: self.cap.release()

# ─────────────────────────────────────────
# Traffic Predictor
# ─────────────────────────────────────────
class TrafficPredictor:
    def __init__(self):
        self.historical_data = []
        self.model_file = "traffic_model.pkl"
        self.load_model()

    def load_model(self):
        if os.path.exists(self.model_file):
            try:
                with open(self.model_file,'rb') as f:
                    self.historical_data = pickle.load(f)
            except: self.historical_data = []

    def save_model(self):
        try:
            with open(self.model_file,'wb') as f:
                pickle.dump(self.historical_data[-10000:],f)
        except: pass

    def add_data(self, data: TrafficData):
        self.historical_data.append(data)
        if len(self.historical_data) % 100 == 0: self.save_model()

    def predict_traffic(self, direction, hour, day_of_week):
        if not self.historical_data: return 10
        rel = [d.vehicle_count for d in self.historical_data if d.direction==direction and d.hour==hour and d.day_of_week==day_of_week]
        if rel: return int(np.mean(rel))
        sim = [d.vehicle_count for d in self.historical_data if d.direction==direction and abs(d.hour-hour)<=1]
        if sim: return int(np.mean(sim))
        return 10

    def get_pattern_analysis(self):
        if not self.historical_data: return pd.DataFrame()
        return pd.DataFrame([{
            'Direction':d.direction,'Hour':d.hour,'Day':d.day_of_week,
            'Vehicle Count':d.vehicle_count,'Wait Time':d.wait_time,'Emergency':d.emergency_detected
        } for d in self.historical_data[-1000:]])

# ─────────────────────────────────────────
# Priority Scoring — count or wait only
# ─────────────────────────────────────────
PRIORITY_MODES = {
    "Vehicle Count": "count",
    "Wait Time":     "wait",
}

def compute_priority_scores(vehicle_counts: Dict[str, int],
                             wait_times: Dict[str, float],
                             mode: str) -> Dict[str, float]:
    """Normalised priority score [0-1] per direction. mode: 'count' | 'wait'"""
    max_count = max(vehicle_counts.values()) or 1
    max_wait  = max(wait_times.values()) or 1
    scores = {}
    for d in vehicle_counts:
        if mode == 'count':
            scores[d] = vehicle_counts[d] / max_count
        else:
            scores[d] = wait_times[d] / max_wait
    return scores

# ─────────────────────────────────────────
# Traffic Signal Controller
# ─────────────────────────────────────────
class TrafficSignalController:
    def __init__(self, video_paths, use_yolo=True, model_size='n', priority_mode='count'):
        self.directions = ['North', 'South', 'East', 'West']
        self.video_streams = {}
        for d in self.directions:
            self.video_streams[d] = VideoStreamReader(
                video_paths.get(d,''), d, use_yolo=use_yolo, model_size=model_size
            )
        self.current_green = 0
        self.min_green_time = 10
        self.max_green_time = 60
        self.yellow_time = 3
        self.base_green_time = 20
        self.max_wait_time = 120
        self.emergency_green_time = 30
        self.last_change = time.time()
        self.green_duration = self.base_green_time
        self.state = 'green'
        self.wait_times = {d: 0.0 for d in self.directions}
        self.wait_time_start = {d: time.time() for d in self.directions}
        self.priority_mode = priority_mode
        self.priority_scores: Dict[str, float] = {d: 0.0 for d in self.directions}
        self.starvation = StarvationTracker()
        self.starvation.initialize(self.directions)
        self.predictor = TrafficPredictor()
        self.vehicle_counts = {d: 0 for d in self.directions}
        self.emergency_status = {d: False for d in self.directions}
        self.emergency_mode = False
        self.emergency_direction = None
        self.emergency_start_time = None
        self.count_history: Dict[str, deque] = {d: deque(maxlen=30) for d in self.directions}

    def start_streams(self):
        for s in self.video_streams.values(): s.start()
    def stop_streams(self):
        for s in self.video_streams.values(): s.stop()

    def update_frames(self):
        for d, stream in self.video_streams.items():
            frame, count, emg = stream.read_frame()
            if frame is not None:
                self.vehicle_counts[d] = count
                self.emergency_status[d] = emg
                self.count_history[d].append(count)

    def check_emergency_vehicles(self):
        for d, has_em in self.emergency_status.items():
            if has_em: return d
        return None

    def _pick_next_direction(self) -> int:
        starving = [d for d in self.directions
                    if d != self.directions[self.current_green] and self.starvation.is_starving(d)]
        if starving:
            chosen = max(starving, key=lambda d: self.priority_scores.get(d, 0))
            return self.directions.index(chosen)
        candidates = [d for d in self.directions if d != self.directions[self.current_green]]
        chosen = max(candidates, key=lambda d: self.priority_scores.get(d, 0))
        return self.directions.index(chosen)

    def calculate_green_time(self, direction: str) -> float:
        count = self.vehicle_counts[direction]
        t = max(self.min_green_time, min(self.max_green_time, count * 2))
        starving_count = sum(1 for d in self.directions
                             if d != direction and self.starvation.is_starving(d))
        if starving_count > 0:
            t = min(t, self.base_green_time * 0.6)
        return t

    def activate_emergency_mode(self, direction):
        self.emergency_mode = True
        self.emergency_direction = direction
        self.emergency_start_time = time.time()
        idx = self.directions.index(direction)
        if self.current_green != idx:
            self.state = 'yellow'
            self.last_change = time.time()

    def deactivate_emergency_mode(self):
        self.emergency_mode = False
        self.emergency_direction = None
        self.emergency_start_time = None

    def update_signal(self):
        now = time.time()
        elapsed = now - self.last_change

        self.priority_scores = compute_priority_scores(
            self.vehicle_counts, self.wait_times, self.priority_mode
        )

        emg_dir = self.check_emergency_vehicles()
        if emg_dir and not self.emergency_mode:
            self.activate_emergency_mode(emg_dir)
        if self.emergency_mode:
            if not self.emergency_status.get(self.emergency_direction, False):
                self.deactivate_emergency_mode()
            elif self.emergency_start_time and (now - self.emergency_start_time > self.emergency_green_time):
                self.deactivate_emergency_mode()

        cur_dir = self.directions[self.current_green]

        for d in self.directions:
            if d != cur_dir:
                self.wait_times[d] = min(now - self.wait_time_start[d], self.max_wait_time)
            else:
                self.wait_times[d] = 0.0
                self.wait_time_start[d] = now

        if self.emergency_mode:
            emg_idx = self.directions.index(self.emergency_direction)
            if self.state == 'yellow' and elapsed >= self.yellow_time:
                self.current_green = emg_idx
                self.state = 'green'
                self.green_duration = self.emergency_green_time
                self.last_change = now
                self.starvation.mark_green(self.emergency_direction)
            elif self.state == 'green' and self.current_green == emg_idx:
                if not self.emergency_status.get(self.emergency_direction, False):
                    self.deactivate_emergency_mode()
            return

        if self.state == 'green':
            if elapsed >= self.green_duration:
                self.state = 'yellow'
                self.last_change = now
                n = datetime.now()
                self.predictor.add_data(TrafficData(
                    direction=cur_dir,
                    vehicle_count=self.vehicle_counts[cur_dir],
                    timestamp=n, wait_time=self.wait_times[cur_dir],
                    hour=n.hour, day_of_week=n.weekday(),
                    emergency_detected=self.emergency_status[cur_dir],
                    priority_score=self.priority_scores.get(cur_dir, 0)
                ))
        elif self.state == 'yellow':
            if elapsed >= self.yellow_time:
                self.state = 'red'
                self.last_change = now
        elif self.state == 'red':
            if elapsed >= 2:
                self.starvation.mark_green(cur_dir)
                for d in self.directions:
                    if d != cur_dir:
                        self.starvation.mark_skipped(d)
                next_idx = self._pick_next_direction()
                next_dir = self.directions[next_idx]
                self.starvation.mark_green(next_dir)
                self.current_green = next_idx
                self.green_duration = self.calculate_green_time(next_dir)
                self.state = 'green'
                self.last_change = now
                self.wait_time_start[next_dir] = now

    def get_signal_state(self, direction):
        cur = self.directions[self.current_green]
        return self.state if direction == cur else 'red'

    def get_time_remaining(self):
        elapsed = time.time() - self.last_change
        if self.state == 'green':    return max(0, self.green_duration - elapsed)
        elif self.state == 'yellow': return max(0, self.yellow_time - elapsed)
        else:                        return max(0, 2 - elapsed)

# ─────────────────────────────────────────
# Session State Init
# ─────────────────────────────────────────
VIDEO_PATHS = {
    'North': 'videos/north.mp4',
    'South': 'videos/east.mp4',
    'East':  'videos/east1.mp4',
    'West':  'videos/west.mp4'
}

if 'controller' not in st.session_state:
    st.session_state.controller = TrafficSignalController(
        VIDEO_PATHS, use_yolo=YOLO_AVAILABLE, model_size='n', priority_mode='count'
    )
    st.session_state.controller.start_streams()

if 'running' not in st.session_state:
    st.session_state.running = False

ctrl = st.session_state.controller

# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Control Panel")

    if st.button("▶️ Start" if not st.session_state.running else "⏸️ Pause",
                 use_container_width=True, type="primary"):
        st.session_state.running = not st.session_state.running

    st.divider()

    st.markdown("### 🎛️ Priority Configuration")
    mode_label = st.selectbox(
        "Priority Mode",
        options=list(PRIORITY_MODES.keys()),
        index=0,
        help=(
            "**Vehicle Count**: Direction with most vehicles goes first.\n\n"
            "**Wait Time**: Direction that waited longest goes first (fairness)."
        )
    )
    ctrl.priority_mode = PRIORITY_MODES[mode_label]

    st.divider()

    st.markdown("### 🛡️ Anti-Starvation")
    ctrl.starvation.STARVATION_THRESHOLD_CYCLES = st.slider(
        "Max Skipped Cycles Before Force-Green",
        1, 8, ctrl.starvation.STARVATION_THRESHOLD_CYCLES,
        help="After this many consecutive skips, a direction gets green regardless of score."
    )
    ctrl.starvation.STARVATION_WAIT_SECONDS = st.slider(
        "Max Wait Before Force-Green (s)",
        30.0, 180.0, ctrl.starvation.STARVATION_WAIT_SECONDS, 5.0,
        help="Direction is force-upgraded after waiting this long."
    )

    st.divider()

    st.markdown("### 🚦 Signal Timing")
    ctrl.min_green_time       = st.slider("Min Green (s)",        5,   30,  ctrl.min_green_time)
    ctrl.max_green_time       = st.slider("Max Green (s)",        30,  120, ctrl.max_green_time)
    ctrl.base_green_time      = st.slider("Base Green (s)",       10,  60,  ctrl.base_green_time)
    ctrl.emergency_green_time = st.slider("Emergency Green (s)",  15,  60,  ctrl.emergency_green_time)

    st.divider()

    st.markdown("### 🤖 Detection")
    if YOLO_AVAILABLE:
        st.success("✅ YOLOv8 Active")
        conf = st.slider("Confidence Threshold", 0.1, 0.9, 0.25, 0.05)
        for s in ctrl.video_streams.values():
            if isinstance(s.detector, YOLOVehicleDetector):
                s.detector.confidence_threshold = conf
    else:
        st.warning("⚠️ YOLO not installed\n`pip install ultralytics`")

# ─────────────────────────────────────────
# UPDATE (when running)
# ─────────────────────────────────────────
if st.session_state.running:
    ctrl.update_frames()
    ctrl.update_signal()

# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────
st.markdown('<div class="main-header">🚦 Smart Traffic Controller</div>', unsafe_allow_html=True)

if ctrl.emergency_mode:
    st.markdown(f"""
    <div class="emergency-banner">
        🚨 EMERGENCY MODE — PRIORITY: {ctrl.emergency_direction.upper()} — ALL OTHERS RED 🚨
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# TOP ROW — System Status Bar
# ─────────────────────────────────────────
mode_cls   = {'count':'mode-count', 'wait':'mode-wait'}[ctrl.priority_mode]
mode_names = {'count':'VEHICLE COUNT PRIORITY', 'wait':'WAIT TIME PRIORITY'}

status_cols = st.columns([2,1,1,1,1])
with status_cols[0]:
    st.markdown(f'<span class="mode-badge {mode_cls}">{mode_names[ctrl.priority_mode]}</span>', unsafe_allow_html=True)
    active_dir = ctrl.directions[ctrl.current_green]
    st.markdown(f"**Active:** {active_dir} &nbsp;|&nbsp; **State:** `{ctrl.state.upper()}` &nbsp;|&nbsp; **Time Left:** `{ctrl.get_time_remaining():.0f}s`")
with status_cols[1]:
    st.metric("Total Vehicles", sum(ctrl.vehicle_counts.values()))
with status_cols[2]:
    max_wait = max(ctrl.wait_times.values())
    st.metric("Max Wait", f"{max_wait:.0f}s", delta="⚠️ HIGH" if max_wait > 90 else None, delta_color="inverse")
with status_cols[3]:
    starving = sum(1 for d in ctrl.directions if ctrl.starvation.is_starving(d))
    st.metric("Starving Dirs", starving, delta="⚠️" if starving else None, delta_color="inverse")
with status_cols[4]:
    emg_any = any(ctrl.emergency_status.values())
    st.metric("Emergency", "🚨 YES" if emg_any else "✅ None")

st.divider()

# ─────────────────────────────────────────
# INTERSECTION OVERVIEW — pure Streamlit (no raw HTML cards)
# ─────────────────────────────────────────
st.subheader("📊 Intersection Overview")

SIGNAL_COLORS = {'green': '🟢', 'yellow': '🟡', 'red': '🔴'}

for i, direction in enumerate(ctrl.directions):
    signal      = ctrl.get_signal_state(direction)
    count       = ctrl.vehicle_counts[direction]
    wait        = ctrl.wait_times[direction]
    score       = ctrl.priority_scores.get(direction, 0.0)
    is_emg      = ctrl.emergency_status[direction]
    is_cur      = (direction == ctrl.directions[ctrl.current_green])
    is_starving = ctrl.starvation.is_starving(direction)
    skipped     = ctrl.starvation.skipped(direction)

    # Choose border colour for the expander header via emoji
    signal_icon = SIGNAL_COLORS.get(signal, '🔴')
    emg_tag     = " 🚨 EMERGENCY" if is_emg else ""
    starv_tag   = " ⚠️ STARVING"  if is_starving and not is_cur else ""
    header      = f"{signal_icon} {direction}{emg_tag}{starv_tag}"

    with st.expander(header, expanded=True):
        col_a, col_b, col_c, col_d = st.columns(4)

        with col_a:
            st.metric("🚗 Vehicles", count)
        with col_b:
            wait_delta = "⚠️ HIGH" if wait > 90 else ("⚠️ MED" if wait > 60 else None)
            st.metric("⏱ Wait (s)", f"{wait:.0f}", delta=wait_delta, delta_color="inverse")
        with col_c:
            st.metric("📊 Priority Score", f"{score:.2f}")
        with col_d:
            if is_cur:
                tr = ctrl.get_time_remaining()
                st.metric("⏳ Time Left", f"{tr:.0f}s")
            else:
                st.metric("🔁 Skipped Cycles", skipped)

        # Priority score progress bar
        st.caption("Priority score")
        st.progress(float(score))

        # Queue visualisation
        car_icons = "🚗" * min(count, 10) + (" +" if count > 10 else "")
        st.caption(f"Queue: {car_icons if car_icons else '—'}")

        if is_starving and not is_cur:
            st.warning(f"⚠️ Starvation detected — {skipped} cycles skipped — will be force-promoted next.")
        if is_emg:
            st.error("🚨 Emergency vehicle detected on this lane!")

st.divider()

# ─────────────────────────────────────────
# VIDEO FEEDS
# ─────────────────────────────────────────
st.subheader("📹 Live Traffic Feeds")
if YOLO_AVAILABLE:
    st.caption("🟢 Car  🟡 Motorcycle  🟠 Bus  🔴 Truck  🔴Box=Emergency")
else:
    st.caption("Background subtraction active — install ultralytics for YOLO")

vcol1, vcol2 = st.columns(2)
vcol3, vcol4 = st.columns(2)
vcols = [vcol1, vcol2, vcol3, vcol4]

for idx, direction in enumerate(ctrl.directions):
    with vcols[idx]:
        signal     = ctrl.get_signal_state(direction)
        stream     = ctrl.video_streams[direction]
        is_emg_dir = ctrl.emergency_mode and direction == ctrl.emergency_direction
        frame      = stream.get_current_frame_with_signal(signal, is_emg_dir)
        frame_rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        st.image(frame_rgb, use_container_width=True, caption=f"{direction} — {signal.upper()}")

st.divider()

# ─────────────────────────────────────────
# ANALYTICS TABS
# ─────────────────────────────────────────
st.subheader("📈 Analytics")
tab1, tab2, tab3, tab4 = st.tabs(["🔴 Real-Time", "🏆 Priority Scores", "🤖 Predictions", "📉 Historical"])

with tab1:
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Vehicle Count by Direction**")
        colors = ['#ff1744' if ctrl.emergency_status[d] else '#00e676' for d in ctrl.vehicle_counts]
        fig = go.Figure(go.Bar(
            x=list(ctrl.vehicle_counts.keys()),
            y=list(ctrl.vehicle_counts.values()),
            marker_color=colors,
            text=list(ctrl.vehicle_counts.values()),
            textposition='outside'
        ))
        fig.update_layout(height=260, margin=dict(t=10,b=10), paper_bgcolor='rgba(0,0,0,0)',
                          plot_bgcolor='rgba(0,0,0,0)', font_color='#e8eaf6',
                          xaxis=dict(gridcolor='#252a38'), yaxis=dict(gridcolor='#252a38'))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("**Wait Times (seconds)**")
        wait_colors = ['#ff1744' if w > 90 else '#ffca28' if w > 60 else '#00e676'
                       for w in ctrl.wait_times.values()]
        fig2 = go.Figure(go.Bar(
            x=list(ctrl.wait_times.keys()),
            y=list(ctrl.wait_times.values()),
            marker_color=wait_colors,
            text=[f"{v:.0f}s" for v in ctrl.wait_times.values()],
            textposition='outside'
        ))
        fig2.update_layout(height=260, margin=dict(t=10,b=10), paper_bgcolor='rgba(0,0,0,0)',
                           plot_bgcolor='rgba(0,0,0,0)', font_color='#e8eaf6',
                           xaxis=dict(gridcolor='#252a38'), yaxis=dict(gridcolor='#252a38'))
        st.plotly_chart(fig2, use_container_width=True)

    with c3:
        st.markdown("**Starvation Status**")
        skip_data = {d: ctrl.starvation.skipped(d) for d in ctrl.directions}
        scolors = ['#ff1744' if ctrl.starvation.is_starving(d) else '#448aff' for d in ctrl.directions]
        fig3 = go.Figure(go.Bar(
            x=list(skip_data.keys()),
            y=list(skip_data.values()),
            marker_color=scolors,
            text=[f"{v} skips" for v in skip_data.values()],
            textposition='outside'
        ))
        fig3.update_layout(height=260, margin=dict(t=10,b=10), paper_bgcolor='rgba(0,0,0,0)',
                           plot_bgcolor='rgba(0,0,0,0)', font_color='#e8eaf6',
                           xaxis=dict(gridcolor='#252a38'), yaxis=dict(gridcolor='#252a38'),
                           yaxis_title="Skipped Cycles")
        st.plotly_chart(fig3, use_container_width=True)

with tab2:
    st.markdown("**Priority Score Breakdown — Current Tick**")
    sc1, sc2 = st.columns(2)

    with sc1:
        dirs = ctrl.directions
        scores_norm = [ctrl.priority_scores.get(d, 0) for d in dirs]
        fig_radar = go.Figure(go.Scatterpolar(
            r=scores_norm + [scores_norm[0]],
            theta=dirs + [dirs[0]],
            fill='toself',
            fillcolor='rgba(0,230,118,0.15)',
            line_color='#00e676',
            name='Priority Score'
        ))
        count_norm = [ctrl.vehicle_counts[d] / (max(ctrl.vehicle_counts.values()) or 1) for d in dirs]
        fig_radar.add_trace(go.Scatterpolar(
            r=count_norm + [count_norm[0]],
            theta=dirs + [dirs[0]],
            fill='toself',
            fillcolor='rgba(68,138,255,0.1)',
            line_color='#448aff',
            name='Vehicle Count (norm)'
        ))
        wait_norm = [ctrl.wait_times[d] / (max(ctrl.wait_times.values()) or 1) for d in dirs]
        fig_radar.add_trace(go.Scatterpolar(
            r=wait_norm + [wait_norm[0]],
            theta=dirs + [dirs[0]],
            fill='toself',
            fillcolor='rgba(224,64,251,0.1)',
            line_color='#e040fb',
            name='Wait Time (norm)'
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0,1], gridcolor='#252a38'),
                       bgcolor='rgba(0,0,0,0)'),
            paper_bgcolor='rgba(0,0,0,0)', font_color='#e8eaf6',
            height=320, legend=dict(orientation='h', y=-0.15)
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with sc2:
        st.markdown("**Score Components**")
        score_df = pd.DataFrame({
            'Direction':      ctrl.directions,
            'Vehicle Count':  [ctrl.vehicle_counts[d] for d in ctrl.directions],
            'Wait Time (s)':  [f"{ctrl.wait_times[d]:.0f}" for d in ctrl.directions],
            'Priority Score': [f"{ctrl.priority_scores.get(d,0):.3f}" for d in ctrl.directions],
            'Skipped Cycles': [ctrl.starvation.skipped(d) for d in ctrl.directions],
            'Starving?':      ['🔴 YES' if ctrl.starvation.is_starving(d) else '✅ No' for d in ctrl.directions],
            'Signal':         [ctrl.get_signal_state(d).upper() for d in ctrl.directions],
        })
        st.dataframe(score_df, use_container_width=True, hide_index=True)

        st.markdown(f"""
**Priority Mode:** `{mode_names[ctrl.priority_mode]}`  
**Anti-starvation kicks in at:** `{ctrl.starvation.STARVATION_THRESHOLD_CYCLES} skipped cycles` or `{ctrl.starvation.STARVATION_WAIT_SECONDS:.0f}s`
        """)

with tab3:
    now_dt    = datetime.now()
    next_hour = (now_dt.hour + 1) % 24
    p1, p2    = st.columns(2)
    with p1:
        st.markdown(f"**Predicted at {next_hour}:00**")
        preds = {d: ctrl.predictor.predict_traffic(d, next_hour, now_dt.weekday()) for d in ctrl.directions}
        fig_p = go.Figure(go.Bar(x=list(preds.keys()), y=list(preds.values()),
                                  marker_color='#448aff', text=list(preds.values()), textposition='outside'))
        fig_p.update_layout(height=260, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                             font_color='#e8eaf6', xaxis=dict(gridcolor='#252a38'), yaxis=dict(gridcolor='#252a38'))
        st.plotly_chart(fig_p, use_container_width=True)
    with p2:
        st.markdown("**Current vs Predicted**")
        cur_preds = {d: ctrl.predictor.predict_traffic(d, now_dt.hour, now_dt.weekday()) for d in ctrl.directions}
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Bar(name='Current', x=ctrl.directions,
                                  y=[ctrl.vehicle_counts[d] for d in ctrl.directions], marker_color='#00e676'))
        fig_cmp.add_trace(go.Bar(name='Predicted', x=ctrl.directions,
                                  y=[cur_preds[d] for d in ctrl.directions], marker_color='#e040fb'))
        fig_cmp.update_layout(barmode='group', height=260, paper_bgcolor='rgba(0,0,0,0)',
                               plot_bgcolor='rgba(0,0,0,0)', font_color='#e8eaf6',
                               xaxis=dict(gridcolor='#252a38'), yaxis=dict(gridcolor='#252a38'))
        st.plotly_chart(fig_cmp, use_container_width=True)

with tab4:
    df = ctrl.predictor.get_pattern_analysis()
    if not df.empty:
        h1, h2 = st.columns(2)
        with h1:
            hourly = df.groupby(['Direction','Hour'])['Vehicle Count'].mean().reset_index()
            fig_h = px.line(hourly, x='Hour', y='Vehicle Count', color='Direction',
                            color_discrete_sequence=['#00e676','#448aff','#e040fb','#ffca28'])
            fig_h.update_layout(height=280, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                                 font_color='#e8eaf6', title="Avg Traffic by Hour")
            st.plotly_chart(fig_h, use_container_width=True)
        with h2:
            wt = df.groupby('Direction')['Wait Time'].mean().reset_index()
            fig_w = px.bar(wt, x='Direction', y='Wait Time', color='Direction',
                           color_discrete_sequence=['#00e676','#448aff','#e040fb','#ffca28'])
            fig_w.update_layout(height=280, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                                 font_color='#e8eaf6', title="Avg Wait by Direction")
            st.plotly_chart(fig_w, use_container_width=True)
        st.dataframe(df.tail(50), use_container_width=True, height=200)
    else:
        st.info("No historical data yet — let the system run to collect data.")

st.divider()

# Vehicle type breakdown
if YOLO_AVAILABLE:
    st.subheader("🚗 Vehicle Type Breakdown")
    vt_counts = {'car':0,'motorcycle':0,'bus':0,'truck':0}
    emg_cnt = 0
    for s in ctrl.video_streams.values():
        if isinstance(s.detector, YOLOVehicleDetector):
            for det in s.detections:
                vt = det['class']
                if vt in vt_counts: vt_counts[vt] += 1
                if det.get('is_emergency',False): emg_cnt += 1
    vc1,vc2,vc3,vc4,vc5 = st.columns(5)
    vc1.metric("🚗 Cars",        vt_counts['car'])
    vc2.metric("🏍️ Motorcycles", vt_counts['motorcycle'])
    vc3.metric("🚌 Buses",       vt_counts['bus'])
    vc4.metric("🚚 Trucks",      vt_counts['truck'])
    vc5.metric("🚨 Emergency",   emg_cnt)

st.divider()

with st.expander("ℹ️ Priority & Anti-Starvation — How It Works"):
    st.markdown(f"""
## Priority Modes

| Mode | Logic | Best For |
|------|-------|---------|
| **Vehicle Count** | Direction with most vehicles wins | High-throughput intersections |
| **Wait Time** | Direction that waited longest wins | Fairness / equal service |

## Anti-Starvation Algorithm

Without starvation control, low-traffic directions can be starved indefinitely in Count priority mode.

**Two triggers force a direction to green:**
1. **Cycle starvation:** Direction skipped ≥ {ctrl.starvation.STARVATION_THRESHOLD_CYCLES} consecutive cycles → promoted to next green
2. **Time starvation:** Direction waited ≥ {ctrl.starvation.STARVATION_WAIT_SECONDS:.0f}s → promoted to next green

When a direction is starving, its green duration is also reduced (capped at 60% of base) so the backed-up queue gets served quickly without hogging the intersection.

## Emergency Override

Emergency vehicles always override all priority logic:
1. Current direction → Yellow (3s)
2. Emergency direction → Green for {ctrl.emergency_green_time}s
3. Auto-releases when vehicle passes or time expires
""")

# ─────────────────────────────────────────
# Auto Refresh
# ─────────────────────────────────────────
if st.session_state.running:
    time.sleep(0.1)
    st.rerun()