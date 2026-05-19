"""
Simulasi_AC_v3.py - Assetto Corsa Integration Version
Modified to support both video file and Assetto Corsa game window capture

CHANGES IN THIS VERSION:
- Added Assetto Corsa window capture using mss (no dxcam)
- Support for command-line arguments to switch between video and AC
- Auto-resize for high-resolution inputs
- Compatible with both video files and live game capture
- Uses win32gui for window detection and mss for screen capture

USAGE:
    # Process video file (default):
    python Simulasi_AC_v3.py
    
    # Capture from Assetto Corsa:
    python Simulasi_AC_v3.py --source ac
    
    # Capture from AC with custom window title:
    python Simulasi_AC_v3.py --source ac --title "Assetto Corsa"
    
    # Set custom FPS for AC capture:
    python Simulasi_AC_v3.py --source ac --ac-fps 60
    
    # Skip YOLO processing on frames for better performance:
    # (0=process every frame, 1=skip every other, 2=skip 2 frames, etc.)
    python Simulasi_AC_v3.py --yolo-skip 2
    python Simulasi_AC_v3.py --source ac --yolo-skip 1
"""

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from tqdm import tqdm
import os
import math
from collections import deque
import time
import threading
import queue
import logging
import argparse
import pickle

try:
    import torch
except Exception:
    torch = None

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============ CONFIGURATION ============
# VIDEO_PATH: str = r"C:\Main Storage\Documents\KULIAH\TUGAS AKHIR\CODING\Video\dashcam_prevention720p.mp4"
VIDEO_PATH: str = r"input_prevention.mp4"
OUTPUT_DIR = "output_lane_offset"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Default FPS to use for Assetto Corsa window capture when requested
DEFAULT_AC_FPS = 30
VIRTUAL_CAM_INDEX = 0  # DirectShow device index for game-to-virtual camera (e.g., OBS VirtualCam)
FORCE_NO_RESIZE = False  # When True, never downscale the input frames

# YOLO Configuration
YOLO_MODEL_PATH = "yolov8s.pt"
YOLO_CONF = 0.45  # Higher confidence for stable detections in good lighting
YOLO_IOU = 0.5  # IOU threshold for NMS - prevents duplicate detections
DETECT_CLASSES = ["car", "truck", "bus"]
YOLO_SKIP_FRAMES = 0  # Process YOLO every N+1 frames (0=every frame, 1=every other, 2=every third, etc.)
YOLO_DEVICE_PREF = "cuda"  # Prefer CUDA for inference when available
YOLO_IMGSZ = 480  # Smaller imgsz for faster inference
YOLO_HALF = True  # Use half precision when CUDA is available

# Lane-change model integration (for BEV warning blink)
LC_MODEL_PATH = "best_model.pt"
LC_SCALER_PATH = os.path.join("data_processed", "scaler.pkl")
LC_FEATURE_WINDOW = 90
LC_WARNING_CONFIDENCE = 0.45
LC_BLINK_HALF_PERIOD_FRAMES = 6  # blink toggle period
FINAL_PREVIEW_HOLD_MS = 2500

# Simple centroid tracking (for per-vehicle temporal features)
TRACK_MATCH_MAX_DIST = 90
TRACK_MAX_AGE_FRAMES = 20

# Lane detection params
CANNY_LOW = 70
CANNY_HIGH = 180
HOUGH_RHO = 2
HOUGH_THETA = np.pi / 180
HOUGH_THRESH = 80
HOUGH_MIN_LINE_LEN = 60
HOUGH_MAX_LINE_GAP = 80

# Heuristic: if the detected right lane marking appears yellow, treat as rightmost lane.
ENABLE_RIGHT_YELLOW_RIGHTMOST = True
YELLOW_HSV_LOWER = (15, 80, 80)   # OpenCV HSV: H[0..179]
YELLOW_HSV_UPPER = (45, 255, 255)
YELLOW_SAMPLE_BAND_PX = 6         # half-size of square patch around sampled points
YELLOW_MIN_RATIO = 0.22           # min yellow pixel ratio across samples
YELLOW_SAMPLES = 10

LANE_WIDTH_METERS = 3.6
AVG_HISTORY = 5
MIN_SLOPE = 0.4
MAX_SLOPE = 2.5
LANE_DOWNSCALE = 0.5  # Downscale factor for lane processing to cut CPU load

# Longitudinal Distance Calibration (Highway Assumptions)
CAMERA_HEIGHT_M = 1.2  # Camera height above road (meters)
CAMERA_PITCH_DEG = 10  # Camera pitch angle (degrees, downward)
CAMERA_PITCH_RAD = np.deg2rad(CAMERA_PITCH_DEG)

# Bird's Eye View Config
BEV_WIDTH = 500
BEV_HEIGHT = 1000
BEV_LANE_WIDTH = 100
BEV_VEHICLE_WIDTH = 35
BEV_VEHICLE_HEIGHT = 60
BEV_DANGER_ZONE = 150

# Colors
BEV_BG_COLOR = (40, 40, 40)
BEV_LANE_LINE_COLOR = (200, 200, 200)
BEV_OBSERVER_COLOR = (0, 255, 255)

# Performance settings
CSV_BATCH_SIZE = 500
WRITE_QUEUE_SIZE = 30
DISPLAY_ENABLED = True
RECORDING_ENABLED = True

# Thread-safe queues
FRAME_QUEUE = queue.Queue(maxsize=1)  # Small queue to process most recent frames, avoid lag
RESULT_QUEUE = queue.Queue(maxsize=5)

SHUTDOWN_FLAG = threading.Event()


class LaneChangeLSTM(torch.nn.Module if torch is not None else object):
    """Model architecture must match train.py for checkpoint loading."""

    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout):
        if torch is None:
            raise RuntimeError("torch is required for LaneChangeLSTM")
        super().__init__()
        self.lstm = torch.nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True,
        )
        self.norm = torch.nn.LayerNorm(hidden_size * 2)
        self.drop = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        last = self.drop(self.norm(out[:, -1, :]))
        return self.head(last)


class LaneChangeInferenceEngine:
    """Per-track online inference helper for lane-change warnings."""

    LABEL_NAMES = {0: "lane_keep", 1: "change_left", 2: "change_right"}
    WARNING_LABELS = {1, 2}

    def __init__(self, model_path, scaler_path, window_size=90, threshold=0.55):
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.window_size = int(window_size)
        self.threshold = float(threshold)

        self.enabled = False
        self.device = None
        self.model = None
        self.scaler = None
        self.track_state = {}
        self.max_stale_frames = 45

        self._load()

    def _load(self):
        if torch is None:
            logger.warning("Lane-change model disabled: torch is not available")
            return

        if not os.path.exists(self.model_path) or not os.path.exists(self.scaler_path):
            logger.warning(
                "Lane-change model disabled: missing '%s' or '%s'",
                self.model_path,
                self.scaler_path,
            )
            return

        try:
            with open(self.scaler_path, "rb") as f:
                self.scaler = pickle.load(f)

            n_features = len(self.scaler.mean_)
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            ckpt = torch.load(self.model_path, map_location=self.device)
            cfg = ckpt["config"]
            self.model = LaneChangeLSTM(
                n_features,
                cfg["hidden_size"],
                cfg["num_layers"],
                cfg["num_classes"],
                cfg["dropout"],
            ).to(self.device)
            self.model.load_state_dict(ckpt["model_state"])
            self.model.eval()
            self.enabled = True
            logger.info(
                "✓ Lane-change model loaded: %s (val F1: %.4f)",
                self.model_path,
                float(ckpt.get("val_f1", 0.0)),
            )
        except Exception as e:
            logger.warning("Lane-change model disabled: %s", e)
            self.enabled = False

    def prune_stale_tracks(self, frame_idx):
        stale = [
            tid
            for tid, state in self.track_state.items()
            if (frame_idx - state.get("last_frame", frame_idx)) > self.max_stale_frames
        ]
        for tid in stale:
            self.track_state.pop(tid, None)

    def update(self, track_id, feature_dict, frame_idx):
        if not self.enabled or track_id is None:
            return "lane_keep", 0.0, False

        state = self.track_state.get(track_id)
        if state is None:
            state = {
                "buffer": deque(maxlen=self.window_size),
                "last_frame": frame_idx,
                "last_cx": None,
                "last_offset_m": None,
                "last_longitudinal_distance_m": None,
            }
            self.track_state[track_id] = state

        cx = float(feature_dict.get("cx", 0.0))
        cy = float(feature_dict.get("cy", 0.0))
        longitudinal_distance_m = float(feature_dict.get("longitudinal_distance_m", 0.0))
        offset_px = float(feature_dict.get("offset_px", 0.0))
        offset_m = float(feature_dict.get("offset_m", 0.0))
        offset_normalized = float(feature_dict.get("offset_normalized", 0.0))
        lane_width_px = float(feature_dict.get("lane_width_px", 0.0))

        vel_cx = 0.0 if state["last_cx"] is None else (cx - state["last_cx"])
        vel_offset_m = 0.0 if state["last_offset_m"] is None else (offset_m - state["last_offset_m"])
        vel_longitudinal_distance_m = (
            0.0
            if state["last_longitudinal_distance_m"] is None
            else (longitudinal_distance_m - state["last_longitudinal_distance_m"])
        )

        row = np.array(
            [
                cx,
                cy,
                longitudinal_distance_m,
                offset_px,
                offset_m,
                offset_normalized,
                lane_width_px,
                vel_cx,
                vel_offset_m,
                vel_longitudinal_distance_m,
            ],
            dtype=np.float32,
        )
        row = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)

        state["buffer"].append(row)
        state["last_frame"] = frame_idx
        state["last_cx"] = cx
        state["last_offset_m"] = offset_m
        state["last_longitudinal_distance_m"] = longitudinal_distance_m

        if len(state["buffer"]) < self.window_size:
            return "lane_keep", 0.0, False

        seq = np.array(state["buffer"], dtype=np.float32)
        seq_scaled = self.scaler.transform(seq)
        x = torch.tensor(seq_scaled[np.newaxis], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        pred_class = int(np.argmax(probs))
        confidence = float(probs[pred_class])
        label = self.LABEL_NAMES[pred_class]
        warning = (pred_class in self.WARNING_LABELS) and (confidence >= self.threshold)
        return label, confidence, warning


def _resolve_yolo_device():
    """Return preferred torch device string, prioritizing CUDA when available."""
    if torch is None:
        return None
    if YOLO_DEVICE_PREF.lower() == "cuda" and torch.cuda.is_available():
        return "cuda"
    if YOLO_DEVICE_PREF.lower().startswith("cuda:") and torch.cuda.is_available():
        # Allow explicit GPU index like cuda:0
        return YOLO_DEVICE_PREF
    # Fallback to CPU
    return "cpu"


def _maybe_enable_cudnn_benchmark():
    if torch is None or not torch.cuda.is_available():
        return
    try:
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass

# ======= Window capture helpers for Assetto Corsa (Windows) =======
try:
    import mss
except Exception:
    mss = None

# Thread-local storage for mss instances (must be created in the thread that will call grab)
_MSS_THREAD_LOCAL = threading.local()

try:
    import win32gui
    import win32con
except Exception:
    win32gui = None
    win32con = None

def find_window(title_substring: str):
    """Find a top-level window whose title contains the substring (case-insensitive)."""
    if win32gui is None:
        return None
    target = title_substring.lower()
    found = None

    def _callback(hwnd, _):
        nonlocal found
        if not win32gui.IsWindowVisible(hwnd):
            return True
        try:
            text = win32gui.GetWindowText(hwnd)
        except Exception:
            text = ""
        if text and target in text.lower():
            found = hwnd
            return False
        return True

    win32gui.EnumWindows(_callback, None)
    return found


def get_client_rect(hwnd: int):
    """Return the client area in screen coordinates: (left, top, right, bottom)."""
    if win32gui is None:
        return 0, 0, 0, 0
    left, top, right, bottom = win32gui.GetClientRect(hwnd)
    top_left = win32gui.ClientToScreen(hwnd, (left, top))
    bottom_right = win32gui.ClientToScreen(hwnd, (right, bottom))
    return top_left[0], top_left[1], bottom_right[0], bottom_right[1]


class WindowCapture:
    """Lightweight VideoCapture-like wrapper that grabs frames from a window using mss.

    Usage: cap = WindowCapture(title_substring='Assetto Corsa', fps=30)
    """
    def __init__(self, title_substring='Assetto Corsa', fps=30):
        self.title = title_substring
        self.fps = float(fps)
        self.hwnd = find_window(self.title) if win32gui is not None else None
        self.opened = self.hwnd is not None
        # Do NOT create an mss instance here: mss on Windows stores handles
        # in thread-local storage and must be created in the thread that will
        # call .grab(). We'll allocate one per thread inside `read()`.
        self.sct = None
        self._last_bbox = None
        self._delay = 1.0 / max(1.0, self.fps)
        self._width = None
        self._height = None
        self._last_capture_time = None  # Track actual capture timing

        if self.opened:
            l, t, r, b = get_client_rect(self.hwnd)
            self._width = max(1, r - l)
            self._height = max(1, b - t)
            self._last_bbox = {'left': l, 'top': t, 'width': self._width, 'height': self._height}
        logger.info(f"WindowCapture initialized: title='{self.title}', hwnd={self.hwnd}, bbox={self._last_bbox}, fps={self.fps}")

    def isOpened(self):
        # Consider the capture 'opened' if we found the window. The actual
        # mss instance is created lazily in the thread that performs grabs.
        return bool(self.opened)

    def read(self):
        if not self.isOpened():
            return False, None
        
        # Throttle frame rate to match target FPS
        if self._last_capture_time is not None:
            elapsed = time.time() - self._last_capture_time
            wait_time = self._delay - elapsed
            if wait_time > 0:
                time.sleep(wait_time)
        
        self._last_capture_time = time.time()
        
        # update bbox in case window moved/resized
        try:
            l, t, r, b = get_client_rect(self.hwnd)
            w = max(1, r - l)
            h = max(1, b - t)
            self._last_bbox = {'left': l, 'top': t, 'width': w, 'height': h}
            # Use a thread-local mss instance so handles are created in this thread
            try:
                _sct = getattr(_MSS_THREAD_LOCAL, 'sct')
            except Exception:
                _sct = None

            if _sct is None:
                if mss is None:
                    logger.debug('mss not available')
                    return False, None
                _sct = mss.mss()
                setattr(_MSS_THREAD_LOCAL, 'sct', _sct)

            sct_img = _sct.grab(self._last_bbox)
            img = np.array(sct_img)
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            return True, img
        except Exception:
            logger.debug(f"WindowCapture.read failed for hwnd={self.hwnd}, bbox={self._last_bbox}", exc_info=True)
            return False, None

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width or 0)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height or 0)
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return 0.0
        return 0.0

    def set(self, prop, value):
        # no-op for most properties; allow position reset
        return True

    def release(self):
        try:
            if self.sct:
                self.sct.close()
        except Exception:
            pass

# ==================================================================

# ============ UTILITY FUNCTIONS ============

def get_next_filename(base_path, extension):
    """Get next available filename with auto-increment"""
    directory = os.path.dirname(base_path)
    basename = os.path.splitext(os.path.basename(base_path))[0]
    
    counter = 1
    while True:
        if counter == 1:
            new_path = os.path.join(directory, f"{basename}{extension}")
        else:
            new_path = os.path.join(directory, f"{basename}_{counter:03d}{extension}")
        
        if not os.path.exists(new_path):
            return new_path
        counter += 1

def test_video_codec(codec_fourcc, fps, frame_size, test_path):
    """Test if a codec actually works by creating and writing a test frame"""
    try:
        # Create test writer
        writer = cv2.VideoWriter(test_path, codec_fourcc, fps, frame_size)
        
        if not writer.isOpened():
            writer.release()
            return False
        
        # Try to write a test frame
        test_frame = np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)
        writer.write(test_frame)
        
        # Release and check if file was created
        writer.release()
        
        if os.path.exists(test_path) and os.path.getsize(test_path) > 0:
            os.remove(test_path)  # Clean up test file
            return True
        
        return False
        
    except Exception as e:
        logger.debug(f"Codec test failed: {e}")
        return False

# ============ BIRD'S EYE VIEW FUNCTIONS ============

def create_birdseye_view():
    """Create empty bird's eye view canvas (cached base template)"""
    bev = np.zeros((BEV_HEIGHT, BEV_WIDTH, 3), dtype=np.uint8)
    bev[:] = BEV_BG_COLOR
    
    center_x = BEV_WIDTH // 2
    left_lane_x = center_x - BEV_LANE_WIDTH
    right_lane_x = center_x + BEV_LANE_WIDTH
    
    # Lane boundaries
    cv2.line(bev, (left_lane_x, 0), (left_lane_x, BEV_HEIGHT), BEV_LANE_LINE_COLOR, 1)
    cv2.line(bev, (right_lane_x, 0), (right_lane_x, BEV_HEIGHT), BEV_LANE_LINE_COLOR, 1)
    
    # Center dashed line
    dash_length, gap_length = 30, 20
    y = 0
    while y < BEV_HEIGHT:
        cv2.line(bev, (center_x, y), (center_x, min(y + dash_length, BEV_HEIGHT)), 
                 BEV_LANE_LINE_COLOR, 1)
        y += dash_length + gap_length
    
    # Danger zone
    danger_y = BEV_HEIGHT - BEV_DANGER_ZONE
    overlay = bev.copy()
    cv2.rectangle(overlay, (left_lane_x, danger_y), (right_lane_x, BEV_HEIGHT), (0, 0, 100), -1)
    cv2.addWeighted(overlay, 0.3, bev, 0.7, 0, bev)
    
    cv2.putText(bev, "DANGER ZONE", (center_x - 70, danger_y + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
    
    # Lane labels
    cv2.putText(bev, "LEFT", (center_x - BEV_LANE_WIDTH - 70, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    cv2.putText(bev, "OUR LANE", (center_x - 45, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(bev, "RIGHT", (center_x + BEV_LANE_WIDTH + 10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    
    # Observer position
    observer_y = BEV_HEIGHT - 30
    observer_pts = np.array([
        [center_x, observer_y],
        [center_x - 25, observer_y + 30],
        [center_x + 25, observer_y + 30]
    ], dtype=np.int32)
    cv2.fillPoly(bev, [observer_pts], BEV_OBSERVER_COLOR)
    cv2.putText(bev, "CAMERA", (center_x - 35, observer_y + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, BEV_OBSERVER_COLOR, 1)
    
    # Draw distance markers (every 10m up to 100m, then 120m and 150m)
    marker_distances = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150]
    for dist in marker_distances:
        # Simple linear mapping for distance markers
        marker_y = int(BEV_HEIGHT - (dist / 100.0) * BEV_HEIGHT)
        if 0 <= marker_y < BEV_HEIGHT:
            cv2.line(bev, (0, marker_y), (BEV_WIDTH, marker_y), (100, 100, 100), 1)
            cv2.putText(bev, f"{dist}m", (5, marker_y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    
    return bev


def apply_bev_recommendation_highlight(bev, decision):
    """Highlight recommended lane region on BEV.

    Spec:
    - If decision == 'RIGHT': add yellow block on right lane.
    - If decision == 'STAY': no change.
    """
    if bev is None or bev.size == 0:
        return
    if decision != "RIGHT":
        return

    center_x = BEV_WIDTH // 2
    right_lane_x = center_x + BEV_LANE_WIDTH

    overlay = bev.copy()
    # Yellow-ish overlay (BGR). Keep semi-transparent.
    cv2.rectangle(overlay, (right_lane_x, 0), (BEV_WIDTH - 1, BEV_HEIGHT - 1), (0, 220, 220), -1)
    cv2.addWeighted(overlay, 0.35, bev, 0.65, 0, bev)

    # Re-draw right boundary line so it stays crisp above the highlight.
    cv2.line(bev, (right_lane_x, 0), (right_lane_x, BEV_HEIGHT), BEV_LANE_LINE_COLOR, 1)

def map_to_birdseye(cx, cy, offset_normalized, frame_height, position=None):
    """Map vehicle position ke fixed slot (manual offset for left/right)"""
    center_x = BEV_WIDTH // 2

    # ====== Manual lateral offset setting (atur di sini) ======
    OFFSET_LEFT  = -170  # piksel dari tengah ke kiri
    OFFSET_RIGHT = 170    # piksel dari tengah ke kanan
    # ===========================================================

    # Tentukan slot posisi lateral
    if position == 'left_side':
        bev_x = center_x + OFFSET_LEFT
    elif position == 'right_side':
        bev_x = center_x + OFFSET_RIGHT
    else:  # center
        bev_x = center_x

    # Posisi longitudinal (depth) tetap berdasarkan tinggi kendaraan di frame
    cy_normalized = cy / frame_height
    depth_factor = cy_normalized ** 1.5
    usable_height = BEV_HEIGHT - 100
    bev_y = int(depth_factor * usable_height)

    return bev_x, bev_y


def draw_vehicle_on_birdseye(
    bev,
    bev_x,
    bev_y,
    position,
    in_danger_zone=False,
    lane_change_warning=False,
    blink_on=False,
):
    """Draw vehicle on bird's eye view with car-like shape"""
    if position == 'center':
        color = (0, 255, 0)
    elif position == 'right_side':
        color = (0, 165, 255)
    else:
        color = (255, 0, 255)
    
    if in_danger_zone:
        color = tuple(int(c * 0.7) for c in color)
        color = (color[0], color[1], min(color[2] + 100, 255))

    # Blink effect: alternate between base color and red when lane-change warning is active.
    if lane_change_warning and blink_on:
        color = (0, 0, 255)
    
    half_w = BEV_VEHICLE_WIDTH // 2
    half_h = BEV_VEHICLE_HEIGHT // 2
    
    x1 = max(0, min(bev_x - half_w, BEV_WIDTH - 1))
    x2 = max(0, min(bev_x + half_w, BEV_WIDTH - 1))
    y1 = max(0, min(bev_y - half_h, BEV_HEIGHT - 1))
    y2 = max(0, min(bev_y + half_h, BEV_HEIGHT - 1))
    
    # Main car body (slightly smaller to make room for details)
    body_margin = 2
    cv2.rectangle(bev, 
                  (x1 + body_margin, y1 + body_margin), 
                  (x2 - body_margin, y2 - body_margin), 
                  color, -1)
    
    # Car outline
    border_color = (255, 255, 255) if in_danger_zone else (0, 0, 0)
    if lane_change_warning:
        border_color = (255, 255, 255) if blink_on else (0, 0, 255)
    cv2.rectangle(bev, (x1, y1), (x2, y2), border_color, 1)
    
    # Windshield (front of car - towards top of BEV)
    windshield_height = int((y2 - y1) * 0.25)
    windshield_color = tuple(int(c * 0.5) for c in color)  # Darker shade
    cv2.rectangle(bev, 
                  (x1 + body_margin + 1, y1 + body_margin + 1), 
                  (x2 - body_margin - 1, y1 + windshield_height), 
                  windshield_color, -1)
    
    # Rear window (back of car)
    rear_window_height = int((y2 - y1) * 0.2)
    cv2.rectangle(bev, 
                  (x1 + body_margin + 1, y2 - rear_window_height), 
                  (x2 - body_margin - 1, y2 - body_margin - 1), 
                  windshield_color, -1)
    
    # Side mirrors (small rectangles on left and right)
    mirror_size = 2
    mirror_color = (200, 200, 200)
    # Left mirror
    cv2.rectangle(bev, 
                  (x1 - 1, bev_y - mirror_size), 
                  (x1 + 1, bev_y + mirror_size), 
                  mirror_color, -1)
    # Right mirror
    cv2.rectangle(bev, 
                  (x2 - 1, bev_y - mirror_size), 
                  (x2 + 1, bev_y + mirror_size), 
                  mirror_color, -1)
    
    # Headlights (two small bright spots at front)
    headlight_color = (255, 255, 200)
    headlight_offset = int((x2 - x1) * 0.25)
    cv2.circle(bev, (x1 + headlight_offset, y1 + 3), 1, headlight_color, -1)
    cv2.circle(bev, (x2 - headlight_offset, y1 + 3), 1, headlight_color, -1)

# ============ LANE DETECTION FUNCTIONS ============

def is_valid_slope(slope):
    abs_slope = abs(slope)
    return MIN_SLOPE < abs_slope < MAX_SLOPE

def average_lane_lines(lines, frame_h):
    if len(lines) == 0:
        return None
    
    valid_lines = []
    for x1, y1, x2, y2 in lines:
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        
        if not is_valid_slope(slope):
            continue
        
        intercept = y1 - slope * x1
        valid_lines.append((slope, intercept))
    
    if len(valid_lines) == 0:
        return None
    
    slope_avg = np.mean([s for s, b in valid_lines])
    intercept_avg = np.mean([b for s, b in valid_lines])
    
    y1 = frame_h
    y2 = int(frame_h * 0.55)
    
    x1 = int((y1 - intercept_avg) / slope_avg)
    x2 = int((y2 - intercept_avg) / slope_avg)
    
    return (x1, y1, x2, y2)

def get_x_at_y(line, y):
    if line is None:
        return None
    
    x1, y1, x2, y2 = line
    
    if abs(y2 - y1) < 0.1:
        return int((x1 + x2) / 2)
    
    t = (y - y1) / (y2 - y1)
    x = x1 + t * (x2 - x1)
    
    if x < -1000 or x > 3000:
        return None
    
    return int(x)

def calculate_longitudinal_distance(cy, frame_height, camera_height=CAMERA_HEIGHT_M, 
                                   pitch_rad=CAMERA_PITCH_RAD):
    """
    Convert pixel Y-coordinate to longitudinal distance in meters.
    
    Uses inverse perspective mapping assuming:
    - Flat road surface
    - Known camera height and pitch angle
    - Highway conditions
    
    Args:
        cy: Y-coordinate of bottom-center of bounding box (pixels)
        frame_height: Frame height (pixels)
        camera_height: Camera mounting height above road (meters)
        pitch_rad: Camera pitch angle (radians, positive = downward)
    
    Returns:
        Longitudinal distance in meters from camera position
    """
    # Normalize y-coordinate (0 = top of frame, 1 = bottom)
    y_norm = cy / frame_height
    
    # Calculate vertical angle from camera optical axis to the point
    # Assumes camera FOV of ~60 degrees (typical for dashcams)
    VERTICAL_FOV_DEG = 60
    VERTICAL_FOV_RAD = np.deg2rad(VERTICAL_FOV_DEG)
    
    # Angle offset from center of frame
    # y_norm = 0.5 corresponds to optical axis
    # y_norm = 1.0 corresponds to bottom of frame
    angle_from_center = (y_norm - 0.5) * VERTICAL_FOV_RAD
    
    # Total angle from horizontal (downward is positive)
    angle_from_horizontal = pitch_rad + angle_from_center
    
    # Ensure angle is looking downward at road
    if angle_from_horizontal <= 0:
        # Looking at or above horizon - return very large distance
        return 200.0  # Maximum measurable distance
    
    # Calculate distance using basic trigonometry
    # distance = height / tan(angle)
    longitudinal_distance = camera_height / np.tan(angle_from_horizontal)
    
    # Clamp to reasonable range for highway (0.5m to 200m)
    longitudinal_distance = np.clip(longitudinal_distance, 0.5, 200.0)
    
    return longitudinal_distance


def calculate_lateral_offset(cx, cy, left_line, right_line):
    if left_line is None or right_line is None:
        return None
    
    left_x = get_x_at_y(left_line, cy)
    right_x = get_x_at_y(right_line, cy)
    
    if left_x is None or right_x is None:
        return None
    
    if right_x < left_x:
        left_x, right_x = right_x, left_x
    
    lane_width_px = right_x - left_x
    
    # Minimum 40px lane width for reliable offset calculation at 540p
    # Lanes narrower than this produce unreliable lateral offset values
    if lane_width_px < 40 or lane_width_px > (1920 * 0.8):
        return None
    
    lane_center_x = (left_x + right_x) / 2
    offset_px = cx - lane_center_x
    offset_m = (offset_px / lane_width_px) * LANE_WIDTH_METERS
    offset_normalized = offset_px / (lane_width_px / 2)
    
    if abs(offset_normalized) < 0.3:
        position = 'center'
    elif offset_normalized > 0:
        position = 'right_side'
    else:
        position = 'left_side'
    
    # Calculate longitudinal distance
    longitudinal_distance_m = calculate_longitudinal_distance(cy, 720)  # Assuming 720p for now
    
    return {
        'lane_left_x': int(left_x),
        'lane_right_x': int(right_x),
        'lane_center_x': int(lane_center_x),
        'lane_width_px': int(lane_width_px),
        'offset_px': int(offset_px),
        'offset_m': round(offset_m, 3),
        'offset_normalized': round(offset_normalized, 3),
        'position': position,
        'longitudinal_distance_m': round(longitudinal_distance_m, 2)
    }

def smooth_line(line_history):
    if len(line_history) == 0:
        return None
    return tuple(np.mean(line_history, axis=0).astype(int))

# ============ ASYNC VIDEO WRITER ============

class AsyncVideoWriter:
    """Async video writer to prevent blocking main thread"""
    
    def __init__(self, output_path, fourcc, fps, frame_size):
        self.output_path = output_path
        self.writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
        
        if not self.writer.isOpened():
            raise RuntimeError(f"Failed to create VideoWriter for {output_path}")
        
        self.queue = queue.Queue(maxsize=WRITE_QUEUE_SIZE)
        self.thread = threading.Thread(target=self._writer_thread, daemon=True)
        self.running = True
        self.frames_written = 0
        self.frames_dropped = 0
        self.thread.start()
        logger.info(f"AsyncVideoWriter started: {output_path}")
    
    def _writer_thread(self):
        """Worker thread for writing frames"""
        while self.running:
            try:
                frame = self.queue.get(timeout=1)
                if frame is None:  # Poison pill
                    break
                self.writer.write(frame)
                self.frames_written += 1
                self.queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error writing frame: {e}")
    
    def write(self, frame):
        """Non-blocking write"""
        try:
            self.queue.put_nowait(frame)
            return True
        except queue.Full:
            self.frames_dropped += 1
            if self.frames_dropped % 10 == 0:
                logger.warning(f"Write buffer full, dropped {self.frames_dropped} frames")
            return False
    
    def release(self):
        """Clean shutdown"""
        logger.info(f"Releasing writer. Written: {self.frames_written}, Dropped: {self.frames_dropped}")
        self.queue.put(None)  # Poison pill
        self.thread.join(timeout=5)
        self.running = False
        self.writer.release()

# ============ BATCH CSV WRITER ============

class BatchCSVWriter:
    """Batch CSV writer to prevent memory overflow"""
    
    def __init__(self, output_path, batch_size=CSV_BATCH_SIZE):
        self.output_path = output_path
        self.batch_size = batch_size
        self.buffer = []
        self.total_rows = 0
        self.is_first_write = True
        logger.info(f"BatchCSVWriter initialized: {output_path}")
    
    def add_row(self, row):
        """Add row to buffer"""
        self.buffer.append(row)
        
        if len(self.buffer) >= self.batch_size:
            self.flush()
    
    def flush(self):
        """Write buffer to CSV"""
        if len(self.buffer) == 0:
            return
        
        try:
            df = pd.DataFrame(self.buffer)
            mode = 'w' if self.is_first_write else 'a'
            header = self.is_first_write
            
            df.to_csv(self.output_path, mode=mode, header=header, index=False)
            
            self.total_rows += len(self.buffer)
            logger.info(f"Flushed {len(self.buffer)} rows to CSV (total: {self.total_rows})")
            
            self.buffer.clear()
            self.is_first_write = False
            
        except Exception as e:
            logger.error(f"Error writing CSV: {e}")
    
    def close(self):
        """Final flush"""
        self.flush()
        logger.info(f"CSV writing complete: {self.total_rows} total rows")

# ============ PERFORMANCE MONITOR ============

class PerformanceMonitor:
    """Monitor and log performance metrics"""
    
    def __init__(self, window_size=30):
        self.fps_history = deque(maxlen=window_size)
        self.alert_threshold = 12.0
        self.last_alert_time = 0
        self.alert_cooldown = 10
    
    def update(self, fps):
        """Update FPS history"""
        self.fps_history.append(fps)
    
    def get_average_fps(self):
        """Get average FPS over window"""
        return np.mean(self.fps_history) if self.fps_history else 0
    
    def check_health(self):
        """Check if performance is acceptable"""
        if len(self.fps_history) < 10:
            return True
        
        avg_fps = self.get_average_fps()
        current_time = time.time()
        
        if avg_fps < self.alert_threshold:
            if current_time - self.last_alert_time > self.alert_cooldown:
                logger.warning(f"⚠️ Low FPS detected: {avg_fps:.2f} (threshold: {self.alert_threshold})")
                self.last_alert_time = current_time
            return False
        
        return True

# ============ MULTI-THREAD PIPELINE FUNCTIONS ============

def frame_reader(cap, frame_queue):
    """Thread: membaca frame dari video."""
    while cap.isOpened() and not SHUTDOWN_FLAG.is_set():
        ret, frame = cap.read()
        if not ret:
            break
        try:
            frame_queue.put(frame, timeout=1)
        except queue.Full:
            if SHUTDOWN_FLAG.is_set():
                break
    
    # Sinyal selesai - pastikan queue tidak blocking
    try:
        frame_queue.put(None, timeout=1)
    except:
        pass

def processor_thread(processor, frame_queue, result_queue):
    """Thread: memproses frame dengan YOLO + lane detection + BEV."""
    frame_idx = 0

    while not SHUTDOWN_FLAG.is_set():
        try:
            frame = frame_queue.get(timeout=1)
        except queue.Empty:
            continue
            
        if frame is None:
            break

        start_t = time.time()
        
        # Resize frame if needed
        if hasattr(processor, 'resize_scale') and processor.resize_scale != 1.0:
            frame = cv2.resize(frame, (processor.width, processor.height))
        
        # Hitung FPS sebelum process
        fps = processor.perf_monitor.get_average_fps() if frame_idx > 0 else 0.0
        
        # Pass FPS ke process_frame
        combined, overlay, bev = processor.process_frame(frame, frame_idx, fps)
        
        end_t = time.time()

        # Update FPS untuk frame berikutnya
        instantaneous_fps = 1.0 / (end_t - start_t + 1e-6)
        processor.perf_monitor.update(instantaneous_fps)

        try:
            result_queue.put((combined, overlay, bev, frame_idx), timeout=1)
        except queue.Full:
            if SHUTDOWN_FLAG.is_set():
                break
        
        frame_idx += 1

    # Sinyal selesai
    try:
        result_queue.put(None, timeout=1)
    except:
        pass


def display_writer(result_queue, async_writer):
    """Thread: menampilkan hasil di layar dan menulis ke video."""
    while not SHUTDOWN_FLAG.is_set():
        try:
            item = result_queue.get(timeout=1)
        except queue.Empty:
            continue
            
        if item is None:
            break
            
        combined, overlay, bev, frame_idx = item
        
        if async_writer is not None:
            async_writer.write(combined)
        
        if DISPLAY_ENABLED:
            # Display only the combined dashboard view
            display_combined = combined.copy()
            
            # Scale down if too large for screen
            max_display_width = 1600
            if combined.shape[1] > max_display_width:
                scale = max_display_width / combined.shape[1]
                display_w = int(combined.shape[1] * scale)
                display_h = int(combined.shape[0] * scale)
                display_combined = cv2.resize(display_combined, (display_w, display_h))
            
            cv2.imshow("Lane Detection Dashboard", display_combined)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                logger.info("User pressed 'q' - shutting down...")
                SHUTDOWN_FLAG.set()
                break


def consume_results_main_thread(result_queue, async_writer):
    """Consume results in main thread.

    On macOS, OpenCV HighGUI calls (cv2.imshow/cv2.waitKey) must run on the
    main thread; calling them from a background thread often crashes/throws.
    """
    if DISPLAY_ENABLED:
        try:
            cv2.namedWindow("Lane Detection Dashboard", cv2.WINDOW_NORMAL)
        except Exception as e:
            logger.error(f"Failed to create display window: {e}. Disabling display.")
            # Fall back to no-display mode.
            globals()["DISPLAY_ENABLED"] = False

    display_failed = False
    last_progress_log = time.time()
    last_display_frame = None

    while not SHUTDOWN_FLAG.is_set():
        try:
            item = result_queue.get(timeout=1)
        except queue.Empty:
            # Periodic progress log so it doesn't look stuck.
            if time.time() - last_progress_log > 30:
                logger.info("Processing still running...")
                last_progress_log = time.time()
            continue

        if item is None:
            break

        combined, _overlay, _bev, _frame_idx = item
        last_display_frame = combined

        if async_writer is not None:
            async_writer.write(combined)

        if DISPLAY_ENABLED and not display_failed:
            try:
                display_combined = combined

                # Scale down if too large for screen
                max_display_width = 1600
                if display_combined.shape[1] > max_display_width:
                    scale = max_display_width / display_combined.shape[1]
                    display_w = int(display_combined.shape[1] * scale)
                    display_h = int(display_combined.shape[0] * scale)
                    display_combined = cv2.resize(display_combined, (display_w, display_h))

                cv2.imshow("Lane Detection Dashboard", display_combined)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("User pressed 'q' - shutting down...")
                    SHUTDOWN_FLAG.set()
                    break
            except Exception as e:
                # Don't crash processing if GUI fails; just disable display.
                logger.error(f"Display failed (imshow/waitKey): {e}. Disabling display.")
                display_failed = True

    # Keep final frame visible briefly so preview does not disappear instantly on short clips.
    if DISPLAY_ENABLED and not display_failed and last_display_frame is not None:
        try:
            final_frame = last_display_frame.copy()
            cv2.putText(
                final_frame,
                "Processing complete - press any key",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            cv2.imshow("Lane Detection Dashboard", final_frame)
            cv2.waitKey(FINAL_PREVIEW_HOLD_MS)
        except Exception:
            pass


def lane_change_decision(objects, ego_offset, params, buffer, ego_position):
    SAFE_FRONT = params["SAFE_FRONT"]
    DANGER_ZONE = params["DANGER_ZONE"]
    MIN_IMPROVEMENT = params["MIN_IMPROVEMENT"]
    EGO_CHANGE_THRESHOLD = params["EGO_CHANGE_THRESHOLD"]

    left = []
    center = []
    right = []

    # === GROUPING ===
    for obj in objects:
        pos = obj["position"]
        dist = obj["distance"]

        if pos == "center":
            center.append(dist)
        elif pos == "left_side":
            left.append(dist)
        elif pos == "right_side":
            right.append(dist)

    def get_front(lst):
        front = [d for d in lst if d > 0]
        return min(front) if front else np.inf

    front_current = get_front(center)
    front_right = get_front(right)

    def is_danger(lst):
        return any(abs(d) < DANGER_ZONE for d in lst)

    danger_right = is_danger(right)
    right_safe = not danger_right and front_right >= SAFE_FRONT

    if ego_position == "LEFT_LANE":
        left_safe = False

    if ego_position == "RIGHT_LANE":
        right_safe = False

    # === EGO LANE CHANGE DETECTION ===
    if abs(ego_offset) > EGO_CHANGE_THRESHOLD:
        decision = "STAY"
    else:
        if front_current >= SAFE_FRONT:
            decision = "STAY"
        else:
            if not right_safe:
                decision = "STAY"
            else:
                improvement = front_right - front_current
                if improvement < MIN_IMPROVEMENT:
                    decision = "STAY"
                else:
                    decision = "RIGHT"

    # === SMOOTHING ===
    buffer.append(decision)
    if len(buffer) > 9:
        buffer.pop(0)

    if len(buffer) == 9 and buffer.count(buffer[0]) == 9:
        return buffer[0]
    else:
        return "STAY"
    
def compute_ego_offset(left_line, right_line, frame_width, frame_height):
    if left_line is None or right_line is None:
        return 0.0

    y = int(frame_height * 0.8)

    def get_x(line):
        x1, y1, x2, y2 = line
        if y2 == y1:
            return x1
        t = (y - y1) / (y2 - y1)
        return x1 + t * (x2 - x1)

    left_x = get_x(left_line)
    right_x = get_x(right_line)

    lane_center = (left_x + right_x) / 2
    ego_x = frame_width / 2

    return ego_x - lane_center


def detect_yellow_on_right_lane(frame_bgr, right_line, frame_height):
    """Return True if pixels around the detected right lane line are mostly yellow.

    This is a heuristic meant to be robust enough for dashcam-like inputs, not a
    perfect semantic classifier.
    """
    if not ENABLE_RIGHT_YELLOW_RIGHTMOST:
        return False
    if frame_bgr is None or right_line is None:
        return False

    x1, y1, x2, y2 = right_line
    if y2 == y1:
        return False

    h, w = frame_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return False

    # Sample along the lower part of the line (more likely to be on-road, less sky).
    y_start = int(max(0, min(h - 1, frame_height * 0.60)))
    y_end = int(max(0, min(h - 1, frame_height * 0.95)))
    if y_end <= y_start:
        return False

    total_px = 0
    yellow_px = 0

    for y in np.linspace(y_start, y_end, num=YELLOW_SAMPLES):
        y = int(y)
        t = (y - y1) / (y2 - y1)
        x = int(x1 + t * (x2 - x1))

        band = int(YELLOW_SAMPLE_BAND_PX)
        x0 = max(0, x - band)
        x1p = min(w, x + band + 1)
        y0 = max(0, y - band)
        y1p = min(h, y + band + 1)
        if x1p <= x0 or y1p <= y0:
            continue

        patch = frame_bgr[y0:y1p, x0:x1p]
        if patch.size == 0:
            continue

        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(YELLOW_HSV_LOWER, dtype=np.uint8), np.array(YELLOW_HSV_UPPER, dtype=np.uint8))
        total_px += int(mask.size)
        yellow_px += int(cv2.countNonZero(mask))

    if total_px == 0:
        return False

    ratio = yellow_px / float(total_px)
    return ratio >= float(YELLOW_MIN_RATIO)

def draw_recommendation(frame, decision):
    color_map = {
        "LEFT": (255, 0, 255),
        "RIGHT": (0, 165, 255),
        "STAY": (0, 255, 0)
    }

    color = color_map.get(decision, (255, 255, 255))

    cv2.putText(frame,
                f"RECOMMENDATION: {decision}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                color,
                2)
    
# ============ MAIN PROCESSING CLASS ============

class LaneOffsetProcessor:
    """Main processor class"""
    
    def __init__(self, video_path, output_dir):
        self.video_path = video_path
        self.output_dir = output_dir
        
        self.model = None
        self.cap = None
        self.async_writer = None
        self.csv_writer = None
        self.perf_monitor = PerformanceMonitor()
        
        self.left_history = []
        self.right_history = []
        self.last_known_boxes = []
        self.consecutive_errors = 0
        self.max_consecutive_errors = 10
        self.yolo_skip_frames = YOLO_SKIP_FRAMES
        self.frame_counter = 0  # Track frames for skipping logic
        self.last_yolo_results = None  # Cache last YOLO detection results
        
        self.stats = {
            'frames_processed': 0,
            'detections': 0,
            'offset_calculated': 0
        }
        
        self.roi_mask = None
        self.bev_template = None
        self.combined_canvas = None

        self.roi_mask_lane = None
        self.lane_scale = LANE_DOWNSCALE
        self.lane_scale_inv = 1.0 / self.lane_scale if self.lane_scale != 0 else 1.0
        self.use_dashboard = DISPLAY_ENABLED or RECORDING_ENABLED

        self.decision_buffer = []

        # Simple centroid tracker state (used to keep per-vehicle temporal features)
        self.track_memory = {}
        self.next_track_id = 1
        self.track_match_max_dist = TRACK_MATCH_MAX_DIST
        self.track_max_age_frames = TRACK_MAX_AGE_FRAMES

        # Lane-change inference engine for BEV warning blink
        self.lane_change_engine = LaneChangeInferenceEngine(
            LC_MODEL_PATH,
            LC_SCALER_PATH,
            window_size=LC_FEATURE_WINDOW,
            threshold=LC_WARNING_CONFIDENCE,
        )

        # Smoothed ego lane position (anti-glitch). Used to disable RIGHT recommendation
        # when ego is already in the rightmost lane.
        self.ego_position_state = "CENTER"
        self._rightmost_true_streak = 0
        self._rightmost_false_streak = 0
        self._leftmost_true_streak = 0
        self._leftmost_false_streak = 0
        
        self.decision_params = {
            "SAFE_FRONT": 35,
            "DANGER_ZONE": 8,
            "MIN_IMPROVEMENT": 10,
            "EGO_CHANGE_THRESHOLD": 50  # pixel
            }

    def _assign_track_ids(self, boxes, frame_idx):
        """Assign stable pseudo track IDs using nearest-centroid matching."""
        if boxes is None or len(boxes) == 0:
            stale = [
                tid
                for tid, state in self.track_memory.items()
                if (frame_idx - state.get("last_seen", frame_idx)) > self.track_max_age_frames
            ]
            for tid in stale:
                self.track_memory.pop(tid, None)
            return []

        centers = []
        for box in boxes:
            x1, y1, x2, y2 = box
            centers.append((int((x1 + x2) / 2), int((y1 + y2) / 2)))

        active_tracks = {
            tid: state
            for tid, state in self.track_memory.items()
            if (frame_idx - state.get("last_seen", frame_idx)) <= self.track_max_age_frames
        }
        used_tracks = set()
        assigned_ids = []

        max_dist_sq = float(self.track_match_max_dist) * float(self.track_match_max_dist)

        for cx, cy in centers:
            best_tid = None
            best_dist_sq = None
            for tid, state in active_tracks.items():
                if tid in used_tracks:
                    continue
                dx = cx - state["cx"]
                dy = cy - state["cy"]
                dist_sq = float(dx * dx + dy * dy)
                if dist_sq > max_dist_sq:
                    continue
                if best_dist_sq is None or dist_sq < best_dist_sq:
                    best_dist_sq = dist_sq
                    best_tid = tid

            if best_tid is None:
                best_tid = self.next_track_id
                self.next_track_id += 1

            used_tracks.add(best_tid)
            assigned_ids.append(best_tid)
            self.track_memory[best_tid] = {"cx": cx, "cy": cy, "last_seen": frame_idx}

        stale = [
            tid
            for tid, state in self.track_memory.items()
            if (frame_idx - state.get("last_seen", frame_idx)) > self.track_max_age_frames
        ]
        for tid in stale:
            self.track_memory.pop(tid, None)

        return assigned_ids

    def _build_roi_masks(self, width, height):
        self.roi_mask = np.zeros((height, width), dtype=np.uint8)
        roi_vertices = np.array([
            [
                (int(0.05 * width), height),
                (int(0.95 * width), height),
                (int(0.65 * width), int(0.45 * height)),
                (int(0.35 * width), int(0.45 * height))
            ]
        ], dtype=np.int32)
        cv2.fillPoly(self.roi_mask, roi_vertices, 255)

        lane_w = max(1, int(width * self.lane_scale))
        lane_h = max(1, int(height * self.lane_scale))
        roi_vertices_lane = np.array([
            [
                (int(0.05 * lane_w), lane_h),
                (int(0.95 * lane_w), lane_h),
                (int(0.65 * lane_w), int(0.45 * lane_h)),
                (int(0.35 * lane_w), int(0.45 * lane_h))
            ]
        ], dtype=np.int32)
        self.roi_mask_lane = np.zeros((lane_h, lane_w), dtype=np.uint8)
        cv2.fillPoly(self.roi_mask_lane, roi_vertices_lane, 255)
    
    def find_working_codec(self, frame_size):
        """Find a working video codec through testing"""
        # Codec priority list (FIXED - removed problematic avc1)
        codecs_to_try = [
            ('XVID', '.avi'),     # Xvid - widely compatible
            ('MJPG', '.avi'),     # Motion JPEG - very reliable
            ('mp4v', '.mp4'),     # MPEG-4 Part 2
            ('X264', '.mp4'),     # H.264 via libx264
            ('FMP4', '.mp4'),     # FFmpeg MPEG-4
            ('DIV3', '.avi'),     # DivX MPEG-4 v3
            ('DIVX', '.avi'),     # DivX
        ]
        
        test_dir = os.path.join(self.output_dir, 'codec_tests')
        os.makedirs(test_dir, exist_ok=True)
        
        logger.info("Testing video codecs...")
        
        for codec_str, ext in codecs_to_try:
            try:
                fourcc = cv2.VideoWriter_fourcc(*codec_str)
                test_path = os.path.join(test_dir, f'test_{codec_str}{ext}')
                
                logger.debug(f"Testing codec: {codec_str}")
                
                if test_video_codec(fourcc, self.fps, frame_size, test_path):
                    logger.info(f"✓ Found working codec: {codec_str} (extension: {ext})")
                    # Clean up test directory
                    try:
                        os.rmdir(test_dir)
                    except:
                        pass
                    return fourcc, ext
                
            except Exception as e:
                logger.debug(f"Codec {codec_str} failed: {e}")
                continue
        
        # Last resort: uncompressed AVI
        logger.warning("No compressed codec worked, using uncompressed AVI (large file size!)")
        return 0, '.avi'  # 0 = uncompressed
    
    def initialize(self):
        """Initialize all components"""
        logger.info("Initializing Lane Offset Processor...")
        
        # Load YOLO model
        try:
            self.device = _resolve_yolo_device()
            self.model = YOLO(YOLO_MODEL_PATH)
            if self.device:
                self.model.to(self.device)
                if YOLO_HALF and torch is not None and self.device.startswith("cuda"):
                    self.model.model.half()  # switch to FP16 for speed
                logger.info(f"✓ YOLO model loaded on {self.device}: {YOLO_MODEL_PATH}")
            else:
                logger.info(f"✓ YOLO model loaded (default device): {YOLO_MODEL_PATH}")
            _maybe_enable_cudnn_benchmark()
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise
        
        # Open video or Assetto Corsa window capture
        try:
            if isinstance(self.video_path, str) and self.video_path.lower().startswith('ac:'):
                logger.info(f"Opening virtual camera index {VIRTUAL_CAM_INDEX} for Assetto Corsa (OBS VirtualCam)")
                self.cap = cv2.VideoCapture(VIRTUAL_CAM_INDEX, cv2.CAP_DSHOW)
            else:
                self.cap = cv2.VideoCapture(self.video_path)

            if not self.cap.isOpened():
                raise SystemExit(f"ERROR: Cannot open video/source {self.video_path}")

            # Get video properties (WindowCapture implements get())
            self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if self.fps == 0 or math.isnan(self.fps):
                self.fps = 30.0
                logger.warning(f"Invalid FPS, using default: {self.fps}")

            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            # Keep original values for logging/recording if needed
            self.orig_width = self.width
            self.orig_height = self.height

            # Auto-resize policy: if input is 1080p or larger, downscale for performance
            # Can be disabled with --no-resize to preserve the original aspect/size
            self.resize_scale = 1.0
            if not FORCE_NO_RESIZE and self.height >= 1080:
                target_h = 480  # Performance priority
                self.resize_scale = float(target_h) / float(self.height)
                self.width = int(self.width * self.resize_scale)
                self.height = int(target_h)
                logger.info(f"Resizing input frames from {self.orig_width}x{self.orig_height} to {self.width}x{self.height} (scale={self.resize_scale:.3f})")
            total_frames = self.cap.get(cv2.CAP_PROP_FRAME_COUNT) if hasattr(self.cap, 'get') else 0
            self.total_frames = int(total_frames) if total_frames and total_frames > 0 else 0

        except Exception:
            raise
        
        logger.info(f"✓ Video: {self.video_path}")
        logger.info(f"  Resolution: {self.width}x{self.height}")
        logger.info(f"  FPS: {self.fps:.2f}")
        logger.info(f"  Total frames: {self.total_frames}")
        
        # Setup output files
        preview_video_base = os.path.join(self.output_dir, "preview_combined")
        output_csv = get_next_filename(os.path.join(self.output_dir, "detections"), ".csv")
        
        # ============ DASHBOARD LAYOUT CONFIGURATION ============
        # Layout: Video on left, BEV on right (scaled to match video height)
        # Stats panel at the bottom spanning full width
        self.stats_panel_height = 80  # Height for bottom stats panel
        self.target_bev_height = self.height  # BEV matches video height
        self.target_bev_width = int(BEV_WIDTH * (self.target_bev_height / BEV_HEIGHT))
        
        # Dashboard dimensions
        combined_width = self.width + self.target_bev_width
        combined_height = self.height + self.stats_panel_height
        
        # Store for use in process_frame
        self.dashboard_width = combined_width
        self.dashboard_height = combined_height
        
        if RECORDING_ENABLED:
            fourcc, ext = self.find_working_codec((combined_width, combined_height))
            preview_video = get_next_filename(preview_video_base, ext)
            
            try:
                self.async_writer = AsyncVideoWriter(preview_video, fourcc, self.fps, 
                                                     (combined_width, combined_height))
            except Exception as e:
                logger.error(f"Failed to create video writer: {e}")
                raise
        else:
            logger.info("Video recording disabled (--no-record)")
            preview_video = "[Recording disabled]"
        
        # Initialize CSV writer
        self.csv_writer = BatchCSVWriter(output_csv)
        
        # Pre-cache ROI mask
        self._build_roi_masks(self.width, self.height)
        logger.info("✓ ROI masks cached")
        
        # Pre-cache BEV template
        self.bev_template = create_birdseye_view()
        logger.info("✓ Bird's eye view template cached")
        
        # Pre-allocate combined canvas
        self.combined_canvas = np.zeros((combined_height, combined_width, 3), dtype=np.uint8)
        logger.info("✓ Combined canvas pre-allocated")
        
        logger.info(f"\n✓ Output files:")
        if RECORDING_ENABLED:
            logger.info(f"  Video: {preview_video}")
        else:
            logger.info(f"  Video: Disabled")
        logger.info(f"  CSV: {output_csv}")
        logger.info("\nInitialization complete!\n")
    
    def process_frame(self, frame, frame_idx, current_fps=0.0):
        timestamp = round(frame_idx / self.fps, 3)
        frame_height = frame.shape[0]
        objects = []
        
        # Frame skipping logic for YOLO
        should_run_yolo = (self.frame_counter % (self.yolo_skip_frames + 1)) == 0
        self.frame_counter += 1
        
        # Lane detection on downscaled frame to reduce CPU load
        lane_w = max(1, int(frame.shape[1] * self.lane_scale))
        lane_h = max(1, int(frame.shape[0] * self.lane_scale))
        lane_frame = cv2.resize(frame, (lane_w, lane_h), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(lane_frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH)

        if self.roi_mask_lane is None or self.roi_mask_lane.shape != (lane_h, lane_w):
            self._build_roi_masks(frame.shape[1], frame.shape[0])

        masked_edges = cv2.bitwise_and(edges, self.roi_mask_lane)
        
        lines_p = cv2.HoughLinesP(
            masked_edges, HOUGH_RHO, HOUGH_THETA, HOUGH_THRESH,
            minLineLength=HOUGH_MIN_LINE_LEN, maxLineGap=HOUGH_MAX_LINE_GAP
        )
        
        left_lines = []
        right_lines = []
        
        if lines_p is not None:
            for line in lines_p:
                x1, y1, x2, y2 = line[0]
                x1 = int(x1 * self.lane_scale_inv)
                y1 = int(y1 * self.lane_scale_inv)
                x2 = int(x2 * self.lane_scale_inv)
                y2 = int(y2 * self.lane_scale_inv)
                if x2 == x1:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                if not is_valid_slope(slope):
                    continue
                if slope < 0:
                    left_lines.append((x1, y1, x2, y2))
                else:
                    right_lines.append((x1, y1, x2, y2))
        
        left_avg = average_lane_lines(left_lines, self.height)
        right_avg = average_lane_lines(right_lines, self.height)
        
        # Extend lines to full frame height
        if left_avg is not None:
            x1, y1, x2, y2 = left_avg
            if y2 != y1:
                slope = (x2 - x1) / (y2 - y1)
                intercept = x1 - slope * y1
                left_avg = (int(intercept + slope * self.height), self.height,
                           int(intercept), 0)
        
        if right_avg is not None:
            x1, y1, x2, y2 = right_avg
            if y2 != y1:
                slope = (x2 - x1) / (y2 - y1)
                intercept = x1 - slope * y1
                right_avg = (int(intercept + slope * self.height), self.height,
                            int(intercept), 0)

        # Smooth using history
        if left_avg is not None:
            self.left_history.append(left_avg)
            if len(self.left_history) > AVG_HISTORY:
                self.left_history.pop(0)
            left_avg = smooth_line(self.left_history)
        elif len(self.left_history) > 0:
            left_avg = self.left_history[-1]
        
        if right_avg is not None:
            self.right_history.append(right_avg)
            if len(self.right_history) > AVG_HISTORY:
                self.right_history.pop(0)
            right_avg = smooth_line(self.right_history)
        elif len(self.right_history) > 0:
            right_avg = self.right_history[-1]
        
        # Create bird's eye view (base)
        bev = self.bev_template.copy()
        # Defer vehicle drawing until after decision is known (so highlight doesn't tint vehicles)
        bev_vehicle_ops = []
        
        # Visualization
        overlay = frame.copy()
        
        if left_avg is not None:
            cv2.line(overlay, (left_avg[0], left_avg[1]), 
                    (left_avg[2], left_avg[3]), (0, 255, 0), 1)
        
        if right_avg is not None:
            cv2.line(overlay, (right_avg[0], right_avg[1]), 
                    (right_avg[2], right_avg[3]), (0, 255, 0), 1)
        
        # YOLO detection with FP16 for speed + frame skipping
        if should_run_yolo:
            try:
                results = self.model(
                    frame,
                    imgsz=YOLO_IMGSZ,
                    half=YOLO_HALF and self.device and self.device.startswith("cuda"),
                    device=self.device if self.device else None,
                    classes=[2, 3, 5, 7],
                    conf=YOLO_CONF,
                    iou=YOLO_IOU,
                    verbose=False
                )

                
                if results[0].boxes is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    confidences = results[0].boxes.conf.cpu().numpy()
                    class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
                    track_ids = self._assign_track_ids(boxes, frame_idx)
                    
                    self.last_known_boxes = (boxes, confidences, class_ids, track_ids)
                    self.last_yolo_results = (boxes, confidences, class_ids, track_ids)
                    self.consecutive_errors = 0
                else:
                    boxes, confidences, class_ids, track_ids = [], [], [], []
                    self.last_yolo_results = (boxes, confidences, class_ids, track_ids)
            
            except Exception as e:
                self.consecutive_errors += 1
                logger.error(f"YOLO failed on frame {frame_idx}: {e}")
                
                if self.consecutive_errors > self.max_consecutive_errors:
                    logger.critical("Too many consecutive YOLO errors!")
                    raise
                
                if self.last_known_boxes:
                    boxes, confidences, class_ids, track_ids = self.last_known_boxes
                else:
                    boxes, confidences, class_ids, track_ids = [], [], [], []
        else:
            # Reuse last YOLO results for skipped frames
            if self.last_yolo_results is not None:
                boxes, confidences, class_ids, track_ids = self.last_yolo_results
            elif self.last_known_boxes:
                boxes, confidences, class_ids, track_ids = self.last_known_boxes
            else:
                boxes, confidences, class_ids, track_ids = [], [], [], []
        
        # Process detections
        for box, conf, cls_id, track_id in zip(boxes, confidences, class_ids, track_ids):
            if conf < YOLO_CONF:
                continue
            
            class_name = self.model.names.get(cls_id, str(cls_id))
            if class_name not in DETECT_CLASSES:
                continue
            
            self.stats['detections'] += 1
            
            x1, y1, x2, y2 = box
            cx = int((x1 + x2) / 2)
            cy = int(y2)
            offset_data = None
            longitudinal_dist = calculate_longitudinal_distance(cy, self.height)
            model_label, model_conf, model_warning = "lane_keep", 0.0, False
            
            # Calculate offset and longitudinal distance
            if left_avg is not None and right_avg is not None:
                # ===== FILTER 3 LAJUR (TAMBAHKAN DI SINI) =====
                y_ref = int(self.height * 0.8)
                
                def get_lane_x(line):
                    x1, y1, x2, y2 = line
                    if y2 == y1:
                        return x1
                    t = (y_ref - y1) / (y2 - y1)
                    return x1 + t * (x2 - x1)

                left_x = get_lane_x(left_avg)
                right_x = get_lane_x(right_avg)
                lane_width = right_x - left_x

                lane_left_bound = left_x - lane_width
                lane_right_bound = right_x + lane_width

                if cx < lane_left_bound or cx > lane_right_bound:
                    continue
                offset_data = calculate_lateral_offset(cx, cy, left_avg, right_avg)
            
                if offset_data is not None:
                    self.stats['offset_calculated'] += 1
                    objects.append({
                        "position": offset_data['position'],
                        "distance": longitudinal_dist
                        })

                    model_label, model_conf, model_warning = self.lane_change_engine.update(
                        track_id,
                        {
                            "cx": cx,
                            "cy": cy,
                            "longitudinal_distance_m": longitudinal_dist,
                            "offset_px": offset_data['offset_px'],
                            "offset_m": offset_data['offset_m'],
                            "offset_normalized": offset_data['offset_normalized'],
                            "lane_width_px": offset_data['lane_width_px'],
                        },
                        frame_idx,
                    )
                   
                # Prepare BEV draw op (draw later, after recommendation highlight)
                if offset_data is not None and abs(offset_data['offset_m']) <= 5.0:
                    bev_x, bev_y = map_to_birdseye(
                        cx, cy, offset_data['offset_normalized'], self.height, offset_data['position']
                    )
                    in_danger = bev_y > (BEV_HEIGHT - BEV_DANGER_ZONE)
                    bev_vehicle_ops.append((
                        bev_x,
                        bev_y,
                        offset_data['position'],
                        in_danger,
                        model_warning,
                        model_conf,
                    ))

            # Visualization
            if offset_data is not None:
                color_map = {'center': (0, 255, 0), 
                            'right_side': (0, 165, 255), 
                            'left_side': (255, 0, 255)}
                color = color_map.get(offset_data['position'], (128, 128, 128))
            else:
                color = (128, 128, 128)
            
            cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), color, 1)
            cv2.circle(overlay, (cx, cy), 5, (0, 0, 255), -1)
            
            if offset_data is not None:
                cv2.line(overlay, (cx, cy), 
                        (offset_data['lane_center_x'], cy), color, 1)
                cv2.circle(overlay, (offset_data['lane_center_x'], cy), 4, (255, 0, 0), -1)
                
                # Display lateral offset
                offset_text = f"Lat:{offset_data['offset_m']:+.2f}m"
                cv2.putText(overlay, offset_text, (cx + 10, cy - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Display longitudinal distance
                dist_text = f"Lon:{longitudinal_dist:.1f}m"
                cv2.putText(overlay, dist_text, (cx + 10, cy - 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                
                # Display position
                cv2.putText(overlay, offset_data['position'], (cx + 10, cy - 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                if model_label != "lane_keep":
                    lc_color = (0, 0, 255) if model_warning else (0, 200, 255)
                    cv2.putText(
                        overlay,
                        f"LC:{model_label} {model_conf:.2f}",
                        (cx + 10, cy - 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        lc_color,
                        1,
                    )
            else:
                # Still show longitudinal distance even without lateral offset
                dist_text = f"Lon:{longitudinal_dist:.1f}m"
                cv2.putText(overlay, dist_text, (cx + 10, cy - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(overlay, "Lat: N/A", (cx + 10, cy - 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            if track_id is not None:
                cv2.putText(overlay, f"ID:{track_id}", (int(x1), int(y1) - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Save to CSV
            row = {
                "frame": int(frame_idx),
                "timestamp": float(timestamp),
                "fps": round(current_fps, 2),
                "track_id": int(track_id) if track_id is not None else None,
                "model_label": model_label,
                "model_conf": round(float(model_conf), 4),
                "model_warning": bool(model_warning),
                "class": class_name,
                "conf": float(conf),
                "x1": int(x1), "y1": int(y1),
                "x2": int(x2), "y2": int(y2),
                "cx": int(cx), "cy": int(cy),
                "longitudinal_distance_m": round(longitudinal_dist, 2)
            }
            
            if offset_data is not None:
                row.update({
                    "lane_left_x": offset_data['lane_left_x'],
                    "lane_right_x": offset_data['lane_right_x'],
                    "lane_center_x": offset_data['lane_center_x'],
                    "lane_width_px": offset_data['lane_width_px'],
                    "offset_px": offset_data['offset_px'],
                    "offset_m": offset_data['offset_m'],
                    "offset_normalized": offset_data['offset_normalized'],
                    "position": offset_data['position'],
                })
            else:
                row.update({
                    "lane_left_x": None, "lane_right_x": None,
                    "lane_center_x": None, "lane_width_px": None,
                    "offset_px": None, "offset_m": None,
                    "offset_normalized": None, "position": None,
                })
            
            self.csv_writer.add_row(row)
        
        # Get stats for dashboard
        avg_fps = self.perf_monitor.get_average_fps()
        lane_detected = left_avg is not None and right_avg is not None
        detection_count = len(boxes) if boxes is not None else 0

        if not self.use_dashboard:
            return overlay, overlay, bev
        
        ego_offset = compute_ego_offset(left_avg, right_avg, self.width, self.height)
        # ===== DETEKSI POSISI EGO (ANTI-GLITCH) =====
        # Target: saat ego berada di lajur paling kanan, rekomendasi RIGHT harus selalu mati.
        # Masalah sebelumnya: ego_position bisa "lompat" (CENTER) saat lane_width/garis lajur noisy,
        # sehingga right_safe kembali True dan rekomendasi RIGHT sempat muncul.
        # Solusi: gunakan evidence berbasis margin garis lajur ke tepi frame + hysteresis beberapa frame.

        rightmost_evidence = None  # True/False/None (None = tidak ada evidence yang valid)
        leftmost_evidence = None

        if left_avg is not None and right_avg is not None:
            y_ref = int(self.height * 0.8)

            def get_lane_x(line):
                x1, y1, x2, y2 = line
                if y2 == y1:
                    return float(x1)
                t = (y_ref - y1) / (y2 - y1)
                return float(x1 + t * (x2 - x1))

            left_x = get_lane_x(left_avg)
            right_x = get_lane_x(right_avg)
            if right_x < left_x:
                left_x, right_x = right_x, left_x

            lane_width = right_x - left_x
            lane_width_valid = 40 <= lane_width <= (self.width * 0.9)

            # Extra heuristic: if the right lane marking is yellow, treat as rightmost.
            yellow_right = detect_yellow_on_right_lane(frame, right_avg, self.height)

            if lane_width_valid:
                right_margin = float(self.width) - float(right_x)
                left_margin = float(left_x)

                right_margin_ratio = right_margin / float(lane_width)
                left_margin_ratio = left_margin / float(lane_width)

                # Ratio lebih stabil daripada threshold absolut, karena mengikuti skala lane_width.
                RIGHT_MARGIN_RATIO_THRESH = 0.35
                LEFT_MARGIN_RATIO_THRESH = 0.35

                # Absolute fallback untuk kasus sudut kamera ekstrem
                RIGHT_EDGE_FRAC = 0.90
                LEFT_EDGE_FRAC = 0.10

                rightmost_evidence = yellow_right or (right_margin_ratio <= RIGHT_MARGIN_RATIO_THRESH) or (
                    right_x >= (self.width * RIGHT_EDGE_FRAC)
                )
                leftmost_evidence = (left_margin_ratio <= LEFT_MARGIN_RATIO_THRESH) or (
                    left_x <= (self.width * LEFT_EDGE_FRAC)
                )
            else:
                # Lane width unstable; we still can use the yellow heuristic.
                yellow_right = detect_yellow_on_right_lane(frame, right_avg, self.height)
                if yellow_right:
                    rightmost_evidence = True

        # Hysteresis untuk mencegah flicker (LOCK cepat, UNLOCK lebih lambat)
        LOCK_FRAMES = 3
        UNLOCK_FRAMES = 8

        if rightmost_evidence is True:
            self._rightmost_true_streak += 1
            self._rightmost_false_streak = 0
        elif rightmost_evidence is False:
            self._rightmost_false_streak += 1
            self._rightmost_true_streak = 0

        if leftmost_evidence is True:
            self._leftmost_true_streak += 1
            self._leftmost_false_streak = 0
        elif leftmost_evidence is False:
            self._leftmost_false_streak += 1
            self._leftmost_true_streak = 0

        # Update state untuk RIGHT_LANE
        if self.ego_position_state == "RIGHT_LANE":
            if rightmost_evidence is False and self._rightmost_false_streak >= UNLOCK_FRAMES:
                self.ego_position_state = "CENTER"
        else:
            if rightmost_evidence is True and self._rightmost_true_streak >= LOCK_FRAMES:
                self.ego_position_state = "RIGHT_LANE"

        # Update state untuk LEFT_LANE (tidak wajib untuk request ini, tapi menjaga konsistensi)
        if self.ego_position_state == "LEFT_LANE":
            if leftmost_evidence is False and self._leftmost_false_streak >= UNLOCK_FRAMES:
                self.ego_position_state = "CENTER"
        else:
            if leftmost_evidence is True and self._leftmost_true_streak >= LOCK_FRAMES:
                self.ego_position_state = "LEFT_LANE"

        # Hindari kondisi aneh: evidence kiri & kanan sama-sama kuat
        if rightmost_evidence is True and leftmost_evidence is True:
            self.ego_position_state = "CENTER"

        ego_position = self.ego_position_state
        
        if ego_position == "LEFT_LANE":
        # blok kiri
            for obj in objects:
                if obj["position"] == "left_side":
                    obj["distance"] = 0

        if ego_position == "RIGHT_LANE":
        # blok kanan
            for obj in objects:
                if obj["position"] == "right_side":
                    obj["distance"] = 0

        decision = lane_change_decision(
            objects, 
            ego_offset, 
            self.decision_params, 
            self.decision_buffer,
            ego_position)

        # Hard clamp (lebih konservatif): RIGHT hanya boleh jika kita yakin bukan lajur paling kanan.
        # - Jika ego_position sudah RIGHT_LANE => STAY
        # - Jika evidence rightmost tidak tersedia/ambigu (None) => STAY
        # - Jika evidence rightmost True => STAY
        if decision == "RIGHT" and (ego_position == "RIGHT_LANE" or rightmost_evidence is not False):
            decision = "STAY"

        self.lane_change_engine.prune_stale_tracks(frame_idx)
        
        # Apply BEV highlight *before* drawing vehicles
        apply_bev_recommendation_highlight(bev, decision)
        blink_on = ((frame_idx // LC_BLINK_HALF_PERIOD_FRAMES) % 2) == 0
        for bev_x, bev_y, position, in_danger, model_warning, _model_conf in bev_vehicle_ops:
            draw_vehicle_on_birdseye(
                bev,
                bev_x,
                bev_y,
                position,
                in_danger_zone=in_danger,
                lane_change_warning=model_warning,
                blink_on=blink_on,
            )

        print(objects, decision)

        draw_recommendation(overlay, decision)
    

        # ============ DASHBOARD LAYOUT RENDERING ============
        self.combined_canvas[:] = 0
        self.combined_canvas[0:self.height, 0:self.width] = overlay

        if bev is not None and bev.size > 0:
            bev_scaled = cv2.resize(
                bev,
                (self.target_bev_width, self.height),  # ⚠️ SAMAKAN HEIGHT
                interpolation=cv2.INTER_LINEAR
            )

            self.combined_canvas[
                0:self.height,
                self.width:self.width + self.target_bev_width
            ] = bev_scaled
        else: print("WARNING: BEV invalid")

        cv2.line(self.combined_canvas, (self.width, 0), 
            (self.width, self.height), (80, 80, 80), 1)

        stats_y_start = self.height
        cv2.line(self.combined_canvas, (0, stats_y_start), 
            (self.dashboard_width, stats_y_start), (80, 80, 80), 1)

        panel_bg_color = (25, 25, 25)
        cv2.rectangle(self.combined_canvas, 
                 (0, stats_y_start), 
                 (self.dashboard_width, self.dashboard_height), 
                 panel_bg_color, -1)

        panel_width = self.dashboard_width
        text_y = stats_y_start + 50
        section_width = panel_width // 3
        divider_color = (60, 60, 60)
        divider_margin = 15

        fps_color = (0, 255, 255) if avg_fps >= 25 else (0, 165, 255) if avg_fps >= 15 else (0, 0, 255)
        cv2.putText(self.combined_canvas, "FPS", (25, stats_y_start + 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        cv2.putText(self.combined_canvas, f"{avg_fps:.1f}", (25, text_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.9, fps_color, 1)

        cv2.line(self.combined_canvas, (section_width, stats_y_start + divider_margin), 
            (section_width, self.dashboard_height - divider_margin), divider_color, 1)

        lane_status = "DETECTED" if lane_detected else "LOST"
        lane_color = (0, 255, 0) if lane_detected else (0, 0, 255)
        cv2.putText(self.combined_canvas, "LANES", (section_width + 20, stats_y_start + 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        cv2.putText(self.combined_canvas, lane_status, (section_width + 20, text_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.9, lane_color, 1)

        cv2.line(self.combined_canvas, (section_width * 2, stats_y_start + divider_margin), 
            (section_width * 2, self.dashboard_height - divider_margin), divider_color, 1)

        cv2.putText(self.combined_canvas, "VEHICLES", (section_width * 2 + 20, stats_y_start + 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        cv2.putText(self.combined_canvas, f"{detection_count}", (section_width * 2 + 20, text_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 1)

        return self.combined_canvas, overlay, bev
    
    def run(self):
        """Main processing loop (threaded pipeline)."""
        logger.info("\n" + "="*60)
        logger.info("STARTING THREADED PIPELINE (SIMPLIFIED BEV MODE)")
        logger.info("="*60)
        
        SHUTDOWN_FLAG.clear()  # Reset flag
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Buat thread untuk setiap pipeline
        reader = threading.Thread(target=frame_reader, args=(self.cap, FRAME_QUEUE), daemon=True)
        processor_t = threading.Thread(target=processor_thread, args=(self, FRAME_QUEUE, RESULT_QUEUE), daemon=True)

        reader.start()
        processor_t.start()

        # IMPORTANT (macOS): HighGUI display must run in main thread.
        try:
            consume_results_main_thread(RESULT_QUEUE, self.async_writer)
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt detected - shutting down...")
            SHUTDOWN_FLAG.set()

        # Ensure background threads stop
        SHUTDOWN_FLAG.set()
        try:
            reader.join(timeout=2)
            processor_t.join(timeout=2)
        except Exception:
            pass

        # Kosongkan queue yang masih tersisa
        self._drain_queues()
        
        self.cleanup()

    def _drain_queues(self):
        """Kosongkan semua queue untuk menghindari blocking"""
        logger.info("Draining queues...")
        
        # Kosongkan FRAME_QUEUE
        while not FRAME_QUEUE.empty():
            try:
                FRAME_QUEUE.get_nowait()
            except:
                break
        
        # Kosongkan RESULT_QUEUE
        while not RESULT_QUEUE.empty():
            try:
                RESULT_QUEUE.get_nowait()
            except:
                break
        
        logger.info("Queues drained")

    
    def cleanup(self):
        """Clean up resources"""
        logger.info("\nCleaning up...")
        
        if self.cap:
            self.cap.release()
        
        if self.async_writer:
            self.async_writer.release()
        
        if self.csv_writer:
            self.csv_writer.close()
        
        cv2.destroyAllWindows()
        
        self.print_statistics()
    
    def print_statistics(self):
        """Print final statistics"""
        logger.info("\n" + "="*60)
        logger.info("PROCESSING COMPLETE")
        logger.info("="*60)
        logger.info(f"Total frames processed: {self.stats['frames_processed']}")
        logger.info(f"Total detections: {self.stats['detections']}")
        
        if self.stats['detections'] > 0:
            offset_pct = (self.stats['offset_calculated'] / self.stats['detections']) * 100
            logger.info(f"Offset calculated: {self.stats['offset_calculated']} ({offset_pct:.1f}%)")
        
        logger.info(f"\nAverage FPS: {self.perf_monitor.get_average_fps():.2f}")
        
        if self.async_writer:
            logger.info(f"Frames written: {self.async_writer.frames_written}")
            logger.info(f"Frames dropped: {self.async_writer.frames_dropped}")
        
        logger.info("="*60)

# ============ MAIN ENTRY POINT ============

def main():
    """Main entry point with CLI support.

    Use `--source ac` to capture Assetto Corsa (use `--title` to set window substring).
    """
    # declare globals before using DEFAULT_AC_FPS in defaults
    global DISPLAY_ENABLED, DEFAULT_AC_FPS, RECORDING_ENABLED, YOLO_SKIP_FRAMES, VIRTUAL_CAM_INDEX, FORCE_NO_RESIZE

    parser = argparse.ArgumentParser(description="Lane offset processor (file or Assetto Corsa window)")
    parser.add_argument('--source', '-s', default=VIDEO_PATH,
                        help='Video file path or "ac" to capture Assetto Corsa')
    parser.add_argument('--title', '-t', default='Assetto Corsa', help='Window title substring for AC capture')
    parser.add_argument('--ac-fps', type=int, default=DEFAULT_AC_FPS, help='FPS for Assetto Corsa capture')
    parser.add_argument('--virtual-index', type=int, default=VIRTUAL_CAM_INDEX,
                        help='DirectShow device index for virtual camera when using --source ac')
    parser.add_argument('--no-resize', action='store_true', help='Do not downscale high-res inputs (preserve original resolution/aspect)')
    parser.add_argument('--yolo-skip', type=int, default=0, help='Skip N frames between YOLO detections (0=no skip, 1=every other, 2=every third, etc.)')
    parser.add_argument('--no-display', action='store_true', help='Disable display windows')
    parser.add_argument('--no-record', action='store_true', help='Disable video recording (CSV only)')
    parser.add_argument('--debug', action='store_true', help='Enable debug logging')
    args = parser.parse_args()

    # Apply runtime settings
    DISPLAY_ENABLED = not args.no_display
    RECORDING_ENABLED = not args.no_record
    DEFAULT_AC_FPS = int(args.ac_fps)
    VIRTUAL_CAM_INDEX = int(args.virtual_index)
    FORCE_NO_RESIZE = bool(args.no_resize)
    YOLO_SKIP_FRAMES = max(0, int(args.yolo_skip))  # Ensure non-negative

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug('Debug logging enabled')

    source = args.source
    if source.lower() == 'ac':
        source = f"ac:{args.title}"

    try:
        processor = LaneOffsetProcessor(source, OUTPUT_DIR)
        processor.initialize()
        processor.run()
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        return 1

    return 0

if __name__ == "__main__":
    exit(main())