"""Lane offset processor using webcam or video file input.

CLI usage:
    python "Program_Update.py"
    python "Program_Update.py" --source webcam
    python "Program_Update.py" --source cam:1
    python "Program_Update.py" --source "path/to/video.mp4"

Useful options:
    --yolo-skip N   Skip N frames between YOLO runs (0 = every frame)
    --no-display    Disable preview window
    --no-record     Disable output video recording (CSV only)
    --no-resize     Keep original input resolution
    --flip          Flip camera 180 degrees (upside down)
    --debug         Enable debug logging

Output:
    Writes CSV detections and optional preview video into output_lane_offset/.
"""

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
import os
import math
from collections import deque
import time
import threading
import queue
import logging
import argparse
from functools import lru_cache

try:
    import torch
except Exception:
    torch = None

from lane_change_predictor_BILSTM import LaneChangePredictor, LABEL_COLORS, LABEL_MAP

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ============ CONFIGURATION ============
VIDEO_PATH: str = "cam:0"
OUTPUT_DIR = "output_lane_offset"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEFAULT_AC_FPS      = 30
VIRTUAL_CAM_INDEX   = 0
FORCE_NO_RESIZE     = False

YOLO_MODEL_PATH = "yolov8s.pt"
YOLO_CONF       = 0.45
YOLO_IOU        = 0.5
DETECT_CLASSES  = ["car", "truck", "bus"]
YOLO_SKIP_FRAMES = 0
YOLO_DEVICE_PREF = "cuda"
YOLO_IMGSZ      = 480
YOLO_HALF       = True

CANNY_LOW           = 70
CANNY_HIGH          = 180
HOUGH_RHO           = 2
HOUGH_THETA         = np.pi / 180
HOUGH_THRESH        = 80
HOUGH_MIN_LINE_LEN  = 60
HOUGH_MAX_LINE_GAP  = 80

ENABLE_RIGHT_YELLOW_RIGHTMOST = True
YELLOW_HSV_LOWER    = (15, 80, 80)
YELLOW_HSV_UPPER    = (45, 255, 255)
YELLOW_SAMPLE_BAND_PX = 6
YELLOW_MIN_RATIO    = 0.22
YELLOW_SAMPLES      = 10

LANE_WIDTH_METERS   = 3.6
AVG_HISTORY         = 5
MIN_SLOPE           = 0.4
MAX_SLOPE           = 2.5
LANE_DOWNSCALE      = 0.5

CAMERA_HEIGHT_M     = 1.2
CAMERA_PITCH_DEG    = 10
CAMERA_PITCH_RAD    = np.deg2rad(CAMERA_PITCH_DEG)

BEV_WIDTH           = 500
BEV_HEIGHT          = 1000
BEV_LANE_WIDTH      = 100
BEV_VEHICLE_WIDTH   = 35
BEV_VEHICLE_HEIGHT  = 60
BEV_DANGER_ZONE     = 150
BEV_BG_COLOR        = (40, 40, 40)
BEV_LANE_LINE_COLOR = (200, 200, 200)
BEV_OBSERVER_COLOR  = (0, 255, 255)

# Optional: replace BEV "DANGER ZONE" text + observer triangle with an icon.
# Put `car.png` next to this file (PredictionRecommendation/car.png) or change the path below.
BEV_CAR_ICON_PATH   = os.path.join(os.path.dirname(__file__), "car.png")
BEV_CAR_ICON_SIZE   = (70, 70)  # (width, height) in pixels

CSV_BATCH_SIZE      = 500
WRITE_QUEUE_SIZE    = 30
DISPLAY_ENABLED     = True
RECORDING_ENABLED   = True
FLIP_CAMERA         = False

# Decision debug overlay (shows why LEFT/RIGHT/STAY was chosen)
DEBUG_DECISION      = False

FILTER_ONCOMING             = True
ONCOMING_CLOSING_SPEED_MPS  = 14.0
ONCOMING_LATERAL_NORM_MIN   = 0.7
TRACK_MATCH_MAX_PX          = 80
TRACK_STALE_SEC             = 0.8

LANE_WIDTH_MIN_PX   = 40
LANE_WIDTH_MAX_FRAC = 0.9

FRAME_QUEUE   = queue.Queue(maxsize=1)
RESULT_QUEUE  = queue.Queue(maxsize=5)
SHUTDOWN_FLAG = threading.Event()


def normalize_source(source_value):
    """Normalize CLI input into canonical webcam/video source format.

    Mirrors the behavior in `Lane_Change.py`:
    - "webcam"/"cam"/"camera" -> "cam:0"
    - "cam:1" (or webcam:/camera:) -> "cam:1"
    - "0" -> "cam:0"
    - otherwise treat as a file path / URL
    """
    source = str(source_value).strip()
    source_lower = source.lower()

    if source_lower in ("webcam", "cam", "camera"):
        return "cam:0"

    if source_lower.startswith(("cam:", "webcam:", "camera:")):
        _, idx_str = source.split(":", 1)
        cam_index = int(idx_str) if idx_str.strip().isdigit() else 0
        return f"cam:{cam_index}"

    if source_lower.isdigit():
        return f"cam:{int(source_lower)}"

    return source


# ============ DEVICE ============

def _resolve_yolo_device():
    if torch is None:
        return None
    if YOLO_DEVICE_PREF.lower() == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"

def _maybe_enable_cudnn_benchmark():
    if torch is None or not torch.cuda.is_available():
        return
    try:
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass


# ============ WINDOW CAPTURE ============

try:
    import mss
except Exception:
    mss = None

_MSS_THREAD_LOCAL = threading.local()

try:
    import win32gui
    import win32con
except Exception:
    win32gui = None
    win32con = None

def find_window(title_substring):
    if win32gui is None:
        return None
    target = title_substring.lower()
    found  = None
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

def get_client_rect(hwnd):
    if win32gui is None:
        return 0, 0, 0, 0
    left, top, right, bottom = win32gui.GetClientRect(hwnd)
    tl = win32gui.ClientToScreen(hwnd, (left, top))
    br = win32gui.ClientToScreen(hwnd, (right, bottom))
    return tl[0], tl[1], br[0], br[1]

class WindowCapture:
    def __init__(self, title_substring='Assetto Corsa', fps=30):
        self.title  = title_substring
        self.fps    = float(fps)
        self.hwnd   = find_window(self.title) if win32gui is not None else None
        self.opened = self.hwnd is not None
        self.sct    = None
        self._last_bbox = None
        self._delay = 1.0 / max(1.0, self.fps)
        self._width = None
        self._height = None
        self._last_capture_time = None
        if self.opened:
            l, t, r, b = get_client_rect(self.hwnd)
            self._width  = max(1, r - l)
            self._height = max(1, b - t)
            self._last_bbox = {'left': l, 'top': t, 'width': self._width, 'height': self._height}

    def isOpened(self):
        return bool(self.opened)

    def read(self):
        if not self.isOpened():
            return False, None
        if self._last_capture_time is not None:
            elapsed = time.time() - self._last_capture_time
            wait    = self._delay - elapsed
            if wait > 0:
                time.sleep(wait)
        self._last_capture_time = time.time()
        try:
            l, t, r, b = get_client_rect(self.hwnd)
            self._last_bbox = {'left': l, 'top': t, 'width': max(1,r-l), 'height': max(1,b-t)}
            try:
                _sct = getattr(_MSS_THREAD_LOCAL, 'sct')
            except Exception:
                _sct = None
            if _sct is None:
                if mss is None:
                    return False, None
                _sct = mss.mss()
                setattr(_MSS_THREAD_LOCAL, 'sct', _sct)
            sct_img = _sct.grab(self._last_bbox)
            img = np.array(sct_img)
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            return True, img
        except Exception:
            return False, None

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:           return self.fps
        if prop == cv2.CAP_PROP_FRAME_WIDTH:   return float(self._width or 0)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:  return float(self._height or 0)
        if prop == cv2.CAP_PROP_FRAME_COUNT:   return 0.0
        return 0.0

    def set(self, prop, value):
        return True

    def release(self):
        try:
            if self.sct:
                self.sct.close()
        except Exception:
            pass


# ============ UTILITY ============

def get_next_filename(base_path, extension):
    directory = os.path.dirname(base_path)
    basename  = os.path.splitext(os.path.basename(base_path))[0]
    counter   = 1
    while True:
        path = os.path.join(directory, f"{basename}{extension}" if counter == 1 else f"{basename}_{counter:03d}{extension}")
        if not os.path.exists(path):
            return path
        counter += 1

def test_video_codec(codec_fourcc, fps, frame_size, test_path):
    try:
        writer = cv2.VideoWriter(test_path, codec_fourcc, fps, frame_size)
        if not writer.isOpened():
            writer.release()
            return False
        writer.write(np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8))
        writer.release()
        if os.path.exists(test_path) and os.path.getsize(test_path) > 0:
            os.remove(test_path)
            return True
        return False
    except Exception:
        return False


# ============ BEV FUNCTIONS ============

@lru_cache(maxsize=8)
def _load_icon_bgra(path: str, width: int, height: int):
    if not path or not os.path.exists(path):
        return None
    icon = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if icon is None:
        return None
    if icon.ndim != 3 or icon.shape[2] not in (3, 4):
        return None
    if icon.shape[2] == 3:
        icon = cv2.cvtColor(icon, cv2.COLOR_BGR2BGRA)
        icon[:, :, 3] = 255
    if width > 0 and height > 0:
        icon = cv2.resize(icon, (int(width), int(height)), interpolation=cv2.INTER_AREA)
    return icon


def _overlay_bgra(dst_bgr: np.ndarray, icon_bgra: np.ndarray, x: int, y: int):
    if dst_bgr is None or icon_bgra is None:
        return
    h, w = icon_bgra.shape[:2]
    if h <= 0 or w <= 0:
        return

    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(dst_bgr.shape[1], int(x) + w)
    y2 = min(dst_bgr.shape[0], int(y) + h)
    if x1 >= x2 or y1 >= y2:
        return

    ix1 = x1 - int(x)
    iy1 = y1 - int(y)
    ix2 = ix1 + (x2 - x1)
    iy2 = iy1 + (y2 - y1)

    roi = dst_bgr[y1:y2, x1:x2]
    icon = icon_bgra[iy1:iy2, ix1:ix2]

    alpha = (icon[:, :, 3:4].astype(np.float32) / 255.0)
    roi[:] = (alpha * icon[:, :, :3].astype(np.float32) + (1.0 - alpha) * roi.astype(np.float32)).astype(np.uint8)

def create_birdseye_view():
    bev      = np.zeros((BEV_HEIGHT, BEV_WIDTH, 3), dtype=np.uint8)
    bev[:]   = BEV_BG_COLOR
    cx       = BEV_WIDTH // 2
    lx       = cx - BEV_LANE_WIDTH
    rx       = cx + BEV_LANE_WIDTH
    cv2.line(bev, (lx, 0), (lx, BEV_HEIGHT), BEV_LANE_LINE_COLOR, 1)
    cv2.line(bev, (rx, 0), (rx, BEV_HEIGHT), BEV_LANE_LINE_COLOR, 1)
    y = 0
    while y < BEV_HEIGHT:
        cv2.line(bev, (cx, y), (cx, min(y+30, BEV_HEIGHT)), BEV_LANE_LINE_COLOR, 1)
        y += 50
    danger_y = BEV_HEIGHT - BEV_DANGER_ZONE
    ov = bev.copy()
    cv2.rectangle(ov, (lx, danger_y), (rx, BEV_HEIGHT), (0, 0, 100), -1)
    cv2.addWeighted(ov, 0.3, bev, 0.7, 0, bev)

    car_icon = _load_icon_bgra(BEV_CAR_ICON_PATH, BEV_CAR_ICON_SIZE[0], BEV_CAR_ICON_SIZE[1])
    if car_icon is None:
        cv2.putText(bev, "DANGER ZONE", (cx-70, danger_y+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 1)
    cv2.putText(bev, "LEFT",     (cx-BEV_LANE_WIDTH-70, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,150), 1)
    cv2.putText(bev, "OUR LANE", (cx-45, 30),                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
    cv2.putText(bev, "RIGHT",    (cx+BEV_LANE_WIDTH+10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,150), 1)
    if car_icon is None:
        oy = BEV_HEIGHT - 30
        cv2.fillPoly(bev, [np.array([[cx,oy],[cx-25,oy+30],[cx+25,oy+30]], np.int32)], BEV_OBSERVER_COLOR)
        cv2.putText(bev, "CAMERA", (cx-35, oy+50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BEV_OBSERVER_COLOR, 1)
    else:
        ih, iw = car_icon.shape[:2]
        icon_x = int(cx - (iw / 2))
        icon_y = int(BEV_HEIGHT - ih - 8)
        _overlay_bgra(bev, car_icon, icon_x, icon_y)
    for dist in [10,20,30,40,50,60,70,80,90,100,120,150]:
        my = int(BEV_HEIGHT - (dist/100.0)*BEV_HEIGHT)
        if 0 <= my < BEV_HEIGHT:
            cv2.line(bev, (0, my), (BEV_WIDTH, my), (100,100,100), 1)
            cv2.putText(bev, f"{dist}m", (5, my-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150,150,150), 1)
    return bev


def apply_bev_recommendation_highlight(bev, decision):
    if bev is None or bev.size == 0 or decision not in ("LEFT", "RIGHT"):
        return
    cx = BEV_WIDTH // 2
    lx = cx - BEV_LANE_WIDTH
    rx = cx + BEV_LANE_WIDTH
    ov = bev.copy()
    if decision == "RIGHT":
        cv2.rectangle(ov, (rx, 0), (BEV_WIDTH-1, BEV_HEIGHT-1), (0,220,220), -1)
        cv2.addWeighted(ov, 0.35, bev, 0.65, 0, bev)
        cv2.line(bev, (rx, 0), (rx, BEV_HEIGHT), BEV_LANE_LINE_COLOR, 1)
    else:
        cv2.rectangle(ov, (0, 0), (lx, BEV_HEIGHT-1), (220,0,220), -1)
        cv2.addWeighted(ov, 0.25, bev, 0.75, 0, bev)
        cv2.line(bev, (lx, 0), (lx, BEV_HEIGHT), BEV_LANE_LINE_COLOR, 1)


def map_to_birdseye(cx, cy, offset_normalized, frame_height, position=None):
    center_x     = BEV_WIDTH // 2
    OFFSET_LEFT  = -170
    OFFSET_RIGHT =  170
    if position == 'left_side':
        bev_x = center_x + OFFSET_LEFT
    elif position == 'right_side':
        bev_x = center_x + OFFSET_RIGHT
    else:
        bev_x = center_x
    cy_norm      = cy / frame_height
    depth_factor = cy_norm ** 1.5
    bev_y        = int(depth_factor * (BEV_HEIGHT - 100))
    return bev_x, bev_y


def draw_vehicle_on_birdseye(bev, bev_x, bev_y, position, in_danger_zone=False,
                              lc_class=None, lc_confidence=0.0,
                              blink_visible=True, blink_phase=0, track_id=None):
    """
    Gambar kendaraan di BEV dengan indikator lane change berkedip SUPER HEBOH.

    lc_class       : int|None -- kelas prediksi LSTM (0/1/2)
    lc_confidence  : float    -- confidence prediksi
    blink_visible  : bool     -- True = fase nyala kedip, False = fase gelap
    blink_phase    : int      -- phase 0-3 untuk animasi multi-layer (warna & glow bergantian)
    track_id       : int|None -- untuk label di BEV
    """
    if position == 'center':
        base_color = (0, 255, 0)
    elif position == 'right_side':
        base_color = (0, 165, 255)
    else:
        base_color = (255, 0, 255)

    if in_danger_zone:
        base_color = tuple(int(c * 0.7) for c in base_color)
        base_color = (base_color[0], base_color[1], min(base_color[2]+100, 255))

    # Kendaraan diprediksi lane change jika kelas bukan Lurus dan confidence cukup
    is_lane_changing = (lc_class is not None and lc_class != 0 and lc_confidence >= 0.40)

    body_color = (255,0,255) if (is_lane_changing and lc_class==1) else \
                 (0,165,255) if (is_lane_changing and lc_class==2) else base_color

    hw = BEV_VEHICLE_WIDTH  // 2
    hh = BEV_VEHICLE_HEIGHT // 2
    x1 = max(0, min(bev_x-hw, BEV_WIDTH-1))
    x2 = max(0, min(bev_x+hw, BEV_WIDTH-1))
    y1 = max(0, min(bev_y-hh, BEV_HEIGHT-1))
    y2 = max(0, min(bev_y+hh, BEV_HEIGHT-1))
    m  = 2

    if is_lane_changing:
        # ── BLINK ENGINE: pakai time.time() agar kedip PASTI real-time ──
        # Frekuensi 4 Hz: nyala 0.13 s, gelap 0.12 s per siklus 0.25 s
        t_now   = time.time()
        nyala   = (t_now % 0.25) < 0.13
        # Fase warna berganti tiap 0.125 s (8 Hz visual variety)
        t_phase = int(t_now / 0.125) % 4

        acx, acy = (x1+x2)//2, (y1+y2)//2

        phase_colors = [
            body_color,
            (255, 255, 255),
            tuple(min(int(c * 1.5), 255) for c in body_color),
            (0, 255, 255) if lc_class == 1 else (255, 255, 0),
        ]
        flash_color  = phase_colors[t_phase]
        border_thick = [4, 7, 4, 7][t_phase]
        glow_pad     = [10, 16, 8, 18][t_phase]

        if nyala:
            # ── LAYER 1: outer glow alpha-blend ──
            gx1 = max(0, x1 - glow_pad); gy1 = max(0, y1 - glow_pad)
            gx2 = min(BEV_WIDTH-1, x2 + glow_pad); gy2 = min(BEV_HEIGHT-1, y2 + glow_pad)
            glow_layer = bev.copy()
            cv2.rectangle(glow_layer, (gx1, gy1), (gx2, gy2),
                          tuple(int(c*0.55) for c in flash_color), -1)
            cv2.addWeighted(glow_layer, 0.50, bev, 0.50, 0, bev)
            cv2.rectangle(bev, (gx1, gy1), (gx2, gy2), flash_color, 2)

            # ── LAYER 2: halo tengah ──
            mid = glow_pad // 2
            cv2.rectangle(bev,
                          (max(0,x1-mid), max(0,y1-mid)),
                          (min(BEV_WIDTH-1,x2+mid), min(BEV_HEIGHT-1,y2+mid)),
                          flash_color, 1)

            # ── LAYER 3: fill body ──
            cv2.rectangle(bev, (x1+m, y1+m), (x2-m, y2-m), flash_color, -1)

            # ── LAYER 4: border dalam tebal ──
            cv2.rectangle(bev, (x1, y1), (x2, y2), (255, 255, 255), border_thick)

            # ── LAYER 5: dua panah arah besar ──
            aLen = 20
            if lc_class == 1:
                cv2.arrowedLine(bev, (acx+aLen, acy),    (acx-aLen, acy),     (255,255,255), 3, tipLength=0.45)
                cv2.arrowedLine(bev, (acx+aLen+4,acy-7), (acx-aLen+4,acy-7),  flash_color,  2, tipLength=0.40)
            else:
                cv2.arrowedLine(bev, (acx-aLen, acy),    (acx+aLen, acy),     (255,255,255), 3, tipLength=0.45)
                cv2.arrowedLine(bev, (acx-aLen-4,acy-7), (acx+aLen-4,acy-7),  flash_color,  2, tipLength=0.40)

            # ── LAYER 6: tanda seru merah ──
            cv2.putText(bev, "!", (max(2, x1-3), max(14, y1-2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

            # ── LAYER 7: label dengan latar flash ──
            lbl = f"{'<< KIRI' if lc_class==1 else 'KANAN >>'} {lc_confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            lx_lbl = max(0, x1)
            ly_lbl = max(th+4, y1-5)
            cv2.rectangle(bev, (lx_lbl, ly_lbl-th-2), (lx_lbl+tw+6, ly_lbl+3),
                          tuple(int(c*0.75) for c in flash_color), -1)
            cv2.rectangle(bev, (lx_lbl, ly_lbl-th-2), (lx_lbl+tw+6, ly_lbl+3), (255,255,255), 1)
            cv2.putText(bev, lbl, (lx_lbl+3, ly_lbl),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

        else:
            # ── FASE GELAP: outline + panah redup, tidak hilang total ──
            cv2.rectangle(bev, (x1+m, y1+m), (x2-m, y2-m),
                          tuple(max(0, int(c*0.18)) for c in body_color), -1)
            cv2.rectangle(bev, (x1, y1), (x2, y2), body_color, 2)
            if lc_class == 1:
                cv2.arrowedLine(bev, (acx+10, acy), (acx-10, acy),
                                tuple(int(c*0.45) for c in body_color), 1, tipLength=0.5)
            else:
                cv2.arrowedLine(bev, (acx-10, acy), (acx+10, acy),
                                tuple(int(c*0.45) for c in body_color), 1, tipLength=0.5)

    else:
        # Kendaraan biasa -- tidak berubah dari aslinya
        cv2.rectangle(bev, (x1+m, y1+m), (x2-m, y2-m), body_color, -1)
        wsc = (255,255,255) if in_danger_zone else (80,80,80)
        cv2.rectangle(bev, (x1,y1), (x2,y2), wsc, 1)
        # Kaca depan
        wh = int((y2-y1)*0.25)
        cv2.rectangle(bev, (x1+m+1, y1+m+1), (x2-m-1, y1+wh), tuple(int(c*0.5) for c in body_color), -1)
        # Spion
        cv2.rectangle(bev, (x1-1, bev_y-2), (x1+1, bev_y+2), (200,200,200), -1)
        cv2.rectangle(bev, (x2-1, bev_y-2), (x2+1, bev_y+2), (200,200,200), -1)

    # Track ID
    if track_id is not None:
        idt = f"ID:{track_id}"
        (tw2,th2),_ = cv2.getTextSize(idt, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        cv2.putText(bev, idt, (max(0,x1), min(BEV_HEIGHT-2, y2+th2+2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180,180,180), 1)


# ============ LANE DETECTION ============

def is_valid_slope(slope):
    return MIN_SLOPE < abs(slope) < MAX_SLOPE

def average_lane_lines(lines, frame_h, frame_w=None, side=None):
    if len(lines) == 0:
        return None
    candidates = []
    for x1, y1, x2, y2 in lines:
        if x2 == x1:
            continue
        slope = (y2-y1)/(x2-x1)
        if not is_valid_slope(slope):
            continue
        intercept = y1 - slope*x1
        try:
            xb = (frame_h - intercept) / slope
        except Exception:
            continue
        if not np.isfinite(xb):
            continue
        candidates.append((float(slope), float(intercept), float(xb)))
    if not candidates:
        return None
    slope_sel     = float(np.mean([s for s,_,_ in candidates]))
    intercept_sel = float(np.mean([b for _,b,_ in candidates]))
    if frame_w is not None and side in ("left","right"):
        cx = float(frame_w)/2.0
        sc = [c for c in candidates if (c[2]<cx if side=="left" else c[2]>cx)]
        if sc:
            slope_sel, intercept_sel, _ = min(sc, key=lambda c: abs(c[2]-cx))
    y1o = frame_h
    y2o = int(frame_h*0.55)
    if abs(slope_sel) < 1e-6:
        return None
    return (int((y1o-intercept_sel)/slope_sel), y1o,
            int((y2o-intercept_sel)/slope_sel), y2o)

def get_x_at_y(line, y):
    if line is None:
        return None
    x1, y1, x2, y2 = line
    if abs(y2-y1) < 0.1:
        return int((x1+x2)/2)
    t = (y-y1)/(y2-y1)
    x = x1 + t*(x2-x1)
    if x < -1000 or x > 3000:
        return None
    return int(x)

def calculate_longitudinal_distance(cy, frame_height,
                                    camera_height=CAMERA_HEIGHT_M,
                                    pitch_rad=CAMERA_PITCH_RAD):
    y_norm = cy / frame_height
    fov_rad = np.deg2rad(60)
    angle   = pitch_rad + (y_norm-0.5)*fov_rad
    if angle <= 0:
        return 200.0
    return float(np.clip(camera_height/np.tan(angle), 0.5, 200.0))

def calculate_lateral_offset(cx, cy, left_line, right_line):
    if left_line is None or right_line is None:
        return None
    lx = get_x_at_y(left_line, cy)
    rx = get_x_at_y(right_line, cy)
    if lx is None or rx is None:
        return None
    if rx < lx:
        lx, rx = rx, lx
    lw = rx - lx
    if lw < 40 or lw > 1920*0.8:
        return None
    lcx = (lx+rx)/2
    opx = cx - lcx
    om  = (opx/lw)*LANE_WIDTH_METERS
    onm = opx/(lw/2)
    pos = 'center' if abs(onm) < 0.3 else ('right_side' if onm > 0 else 'left_side')
    return {
        'lane_left_x'            : int(lx),
        'lane_right_x'           : int(rx),
        'lane_center_x'          : int(lcx),
        'lane_width_px'          : int(lw),
        'offset_px'              : int(opx),
        'offset_m'               : round(om, 3),
        'offset_normalized'      : round(onm, 3),
        'position'               : pos,
        'longitudinal_distance_m': round(calculate_longitudinal_distance(cy, 720), 2),
    }

def smooth_line(history):
    if not history:
        return None
    return tuple(np.mean(history, axis=0).astype(int))


def fit_line_from_segments(segments, frame_h, y_top_frac=0.55):
    """Fit a single line (x1,y1,x2,y2) from multiple Hough segments.

    Unlike average_lane_lines(..., side=...), this does not bias toward the image center.
    """
    if not segments:
        return None
    candidates = []
    for x1, y1, x2, y2 in segments:
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if not is_valid_slope(slope):
            continue
        intercept = y1 - slope * x1
        candidates.append((float(slope), float(intercept)))
    if not candidates:
        return None
    slope_sel = float(np.mean([s for s, _ in candidates]))
    intercept_sel = float(np.mean([b for _, b in candidates]))
    if abs(slope_sel) < 1e-6:
        return None
    y1o = int(frame_h)
    y2o = int(frame_h * float(y_top_frac))
    x1o = int((y1o - intercept_sel) / slope_sel)
    x2o = int((y2o - intercept_sel) / slope_sel)
    return (x1o, y1o, x2o, y2o)


def line_edge_support_stats(line, edge_img, y_start_frac=0.60, y_end_frac=0.95, band_px=3, step_px=6):
    """Measure how well a fitted line is supported by Canny edges.

    Returns coverage ratio and maximum consecutive gap ratio.
    Solid lines tend to have higher coverage and shorter max gaps.
    """
    if line is None or edge_img is None:
        return None
    h, w = edge_img.shape[:2]
    ys = int(max(0, min(h - 1, h * float(y_start_frac))))
    ye = int(max(0, min(h - 1, h * float(y_end_frac))))
    if ye <= ys:
        return None

    hit = []
    for y in range(ys, ye + 1, max(1, int(step_px))):
        x = get_x_at_y(line, y)
        if x is None:
            hit.append(0)
            continue
        x = int(x)
        b = int(max(1, band_px))
        x1 = max(0, x - b)
        x2 = min(w, x + b + 1)
        y1 = max(0, y - b)
        y2 = min(h, y + b + 1)
        patch = edge_img[y1:y2, x1:x2]
        hit.append(1 if patch.size > 0 and np.any(patch > 0) else 0)

    n = len(hit)
    if n == 0:
        return None
    coverage = float(sum(hit)) / float(n)

    # max consecutive zeros
    max_gap = 0
    cur = 0
    for v in hit:
        if v == 0:
            cur += 1
            if cur > max_gap:
                max_gap = cur
        else:
            cur = 0
    max_gap_ratio = float(max_gap) / float(n)

    return {
        "coverage": coverage,
        "max_gap_ratio": max_gap_ratio,
        "samples": n,
    }


def classify_line_style_from_edges(line, edge_img):
    """Classify a line as solid/dashed/unknown using edge support stats."""
    st = line_edge_support_stats(line, edge_img)
    if not st:
        return {"style": "unknown", "score": None, **(st or {})}
    cov = float(st["coverage"])
    gap = float(st["max_gap_ratio"])
    # Score favors continuous lines.
    score = cov - 0.7 * gap

    # Heuristics: tuneable, but robust enough for outer-boundary inference.
    if cov >= 0.62 and gap <= 0.22:
        style = "solid"
    elif cov <= 0.55 and gap >= 0.28:
        style = "dashed"
    else:
        style = "unknown"
    return {"style": style, "score": float(score), **st}


def select_outer_boundary_from_segments(segments, side, yref, edge_img, bin_px=50):
    """Select the most likely outer boundary line on a given side.

    We bin Hough segments by x position at yref, fit a line per bin, then pick among the
    outermost bins the line with the best 'solid' support score.
    """
    if not segments:
        return None

    # Bucket segments by x_at_yref
    buckets = {}
    for s in segments:
        x = get_x_at_y(s, int(yref))
        if x is None:
            continue
        b = int(x // max(1, int(bin_px)))
        buckets.setdefault(b, []).append(s)
    if not buckets:
        return None

    # Sort bins by their mean x (outermost first)
    bin_items = []
    for b, segs in buckets.items():
        xs = [get_x_at_y(seg, int(yref)) for seg in segs]
        xs = [x for x in xs if x is not None]
        if not xs:
            continue
        bin_items.append((float(np.mean(xs)), b, segs))
    if not bin_items:
        return None
    reverse = True if str(side) == "right" else False
    bin_items.sort(key=lambda t: t[0], reverse=reverse)

    # Evaluate top few outer bins
    best = None
    for mean_x, b, segs in bin_items[:4]:
        line = fit_line_from_segments(segs, frame_h=edge_img.shape[0])
        if line is None:
            continue
        st = classify_line_style_from_edges(line, edge_img)
        x_line = get_x_at_y(line, int(yref))
        cand = {
            "line": line,
            "x": x_line,
            "mean_x": mean_x,
            **st,
            "n_segs": int(len(segs)),
        }
        if best is None:
            best = cand
            continue
        # Prefer solid style, then higher score, then outermost
        best_solid = (best.get("style") == "solid")
        cand_solid = (cand.get("style") == "solid")
        if cand_solid and not best_solid:
            best = cand
        elif cand_solid == best_solid:
            if (cand.get("score") or -1e9) > (best.get("score") or -1e9):
                best = cand
    return best

def detect_yellow_on_right_lane(frame_bgr, right_line, frame_height):
    if not ENABLE_RIGHT_YELLOW_RIGHTMOST or frame_bgr is None or right_line is None:
        return False
    x1, y1, x2, y2 = right_line
    if y2 == y1:
        return False
    h, w = frame_bgr.shape[:2]
    ys = int(max(0, min(h-1, frame_height*0.60)))
    ye = int(max(0, min(h-1, frame_height*0.95)))
    if ye <= ys:
        return False
    total, yellow = 0, 0
    for y in np.linspace(ys, ye, num=YELLOW_SAMPLES):
        y = int(y)
        t = (y-y1)/(y2-y1)
        x = int(x1 + t*(x2-x1))
        b = int(YELLOW_SAMPLE_BAND_PX)
        patch = frame_bgr[max(0,y-b):min(h,y+b+1), max(0,x-b):min(w,x+b+1)]
        if patch.size == 0:
            continue
        hsv  = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        # Strict + relaxed mask to handle faded yellow
        mask_strict = cv2.inRange(hsv, np.array(YELLOW_HSV_LOWER, np.uint8), np.array(YELLOW_HSV_UPPER, np.uint8))
        low_relaxed = (int(YELLOW_HSV_LOWER[0]), 40, 60)
        high_relaxed = (int(YELLOW_HSV_UPPER[0]), 255, 255)
        mask_relaxed = cv2.inRange(hsv, np.array(low_relaxed, np.uint8), np.array(high_relaxed, np.uint8))
        mask = cv2.bitwise_or(mask_strict, mask_relaxed)
        total  += mask.size
        yellow += cv2.countNonZero(mask)
    return (yellow/total >= YELLOW_MIN_RATIO) if total > 0 else False


def detect_yellow_on_edge(frame_bgr, side="right", frame_height=None):
    """Detect yellow markings near the image edge.

    Helps infer rightmost/leftmost lane when the chosen lane boundary line is an inner dashed line,
    but an outer solid (often yellow) shoulder/median marking is visible.
    """
    if frame_bgr is None:
        return False
    h, w = frame_bgr.shape[:2]
    if frame_height is None:
        frame_height = h

    ys = int(max(0, min(h-1, frame_height*0.60)))
    ye = int(max(0, min(h-1, frame_height*0.95)))
    if ye <= ys:
        return False

    strip_w = max(6, int(0.06*w))
    if str(side).lower().startswith("r"):
        x1, x2 = max(0, w-strip_w), w
    else:
        x1, x2 = 0, min(w, strip_w)

    roi = frame_bgr[ys:ye, x1:x2]
    if roi.size == 0:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    edge_count = int(cv2.countNonZero(edges))
    if edge_count < 120:
        return False

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask_strict = cv2.inRange(hsv, np.array(YELLOW_HSV_LOWER, np.uint8), np.array(YELLOW_HSV_UPPER, np.uint8))
    low_relaxed = (int(YELLOW_HSV_LOWER[0]), 40, 60)
    high_relaxed = (int(YELLOW_HSV_UPPER[0]), 255, 255)
    mask_relaxed = cv2.inRange(hsv, np.array(low_relaxed, np.uint8), np.array(high_relaxed, np.uint8))
    mask = cv2.bitwise_or(mask_strict, mask_relaxed)

    edge_mask = edges > 0
    yellow_on_edges = int(np.count_nonzero((mask > 0) & edge_mask))
    score = float(yellow_on_edges) / float(edge_count) if edge_count > 0 else 0.0
    return score >= 0.20


def detect_white_on_edge(frame_bgr, side="right", frame_height=None):
    """Detect white lane/shoulder markings near the image edge.

    Uses HSV whiteness (low S, high V) gated by Canny edges to avoid bright non-line regions.
    """
    if frame_bgr is None:
        return False
    h, w = frame_bgr.shape[:2]
    if frame_height is None:
        frame_height = h

    ys = int(max(0, min(h-1, frame_height*0.60)))
    ye = int(max(0, min(h-1, frame_height*0.95)))
    if ye <= ys:
        return False

    strip_w = max(6, int(0.06*w))
    if str(side).lower().startswith("r"):
        x1, x2 = max(0, w-strip_w), w
    else:
        x1, x2 = 0, min(w, strip_w)

    roi = frame_bgr[ys:ye, x1:x2]
    if roi.size == 0:
        return False

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    edge_count = int(cv2.countNonZero(edges))
    if edge_count < 120:
        return False

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    white = (s <= 60) & (v >= 180)
    edge_mask = edges > 0
    white_on_edges = int(np.count_nonzero(white & edge_mask))
    score = float(white_on_edges) / float(edge_count) if edge_count > 0 else 0.0
    return score >= 0.22


# ============ WRITERS & MONITOR ============

class AsyncVideoWriter:
    def __init__(self, path, fourcc, fps, size):
        self.writer = cv2.VideoWriter(path, fourcc, fps, size)
        if not self.writer.isOpened():
            raise RuntimeError(f"Cannot create VideoWriter: {path}")
        self.queue          = queue.Queue(maxsize=WRITE_QUEUE_SIZE)
        self.thread         = threading.Thread(target=self._run, daemon=True)
        self.running        = True
        self.frames_written = 0
        self.frames_dropped = 0
        self.thread.start()

    def _run(self):
        while self.running:
            try:
                f = self.queue.get(timeout=1)
                if f is None:
                    break
                self.writer.write(f)
                self.frames_written += 1
                self.queue.task_done()
            except queue.Empty:
                continue

    def write(self, frame):
        try:
            self.queue.put_nowait(frame)
            return True
        except queue.Full:
            self.frames_dropped += 1
            return False

    def release(self):
        self.queue.put(None)
        self.thread.join(timeout=5)
        self.running = False
        self.writer.release()

class BatchCSVWriter:
    def __init__(self, path, batch_size=CSV_BATCH_SIZE):
        self.path    = path
        self.bs      = batch_size
        self.buf     = []
        self.total   = 0
        self.first   = True

    def add_row(self, row):
        self.buf.append(row)
        if len(self.buf) >= self.bs:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        pd.DataFrame(self.buf).to_csv(self.path, mode='w' if self.first else 'a',
                                       header=self.first, index=False)
        self.total += len(self.buf)
        self.buf.clear()
        self.first = False

    def close(self):
        self.flush()

class PerformanceMonitor:
    def __init__(self, window=30):
        self.hist = deque(maxlen=window)
    def update(self, fps):
        self.hist.append(fps)
    def get_average_fps(self):
        return float(np.mean(self.hist)) if self.hist else 0.0


# ============ PIPELINE THREADS ============

def frame_reader(cap, fq):
    while cap.isOpened() and not SHUTDOWN_FLAG.is_set():
        ret, frame = cap.read()
        if not ret:
            break
        if FLIP_CAMERA:
            try:
                frame = cv2.flip(frame, -1)
            except Exception:
                pass
        try:
            fq.put(frame, timeout=1)
        except queue.Full:
            if SHUTDOWN_FLAG.is_set():
                break
    try:
        fq.put(None, timeout=1)
    except Exception:
        pass

def processor_thread(processor, fq, rq):
    idx = 0
    while not SHUTDOWN_FLAG.is_set():
        try:
            frame = fq.get(timeout=1)
        except queue.Empty:
            continue
        if frame is None:
            break
        if hasattr(processor,'resize_scale') and processor.resize_scale != 1.0:
            frame = cv2.resize(frame, (processor.width, processor.height))
        fps = processor.perf_monitor.get_average_fps() if idx > 0 else 0.0
        t0  = time.time()
        combined, overlay, bev = processor.process_frame(frame, idx, fps)
        processor.perf_monitor.update(1.0/(time.time()-t0+1e-6))
        try:
            rq.put((combined, overlay, bev, idx), timeout=1)
        except queue.Full:
            if SHUTDOWN_FLAG.is_set():
                break
        idx += 1
    try:
        rq.put(None, timeout=1)
    except Exception:
        pass

def consume_results_main_thread(rq, async_writer):
    if DISPLAY_ENABLED:
        try:
            cv2.namedWindow("Lane Detection Dashboard", cv2.WINDOW_NORMAL)
        except Exception as e:
            logger.error(f"Cannot create window: {e}")
    display_failed = False
    last_log = time.time()
    while not SHUTDOWN_FLAG.is_set():
        try:
            item = rq.get(timeout=1)
        except queue.Empty:
            if time.time()-last_log > 30:
                logger.info("Processing...")
                last_log = time.time()
            continue
        if item is None:
            break
        combined, _, _, _ = item
        if async_writer is not None:
            async_writer.write(combined)
        if DISPLAY_ENABLED and not display_failed:
            try:
                disp = combined
                if disp.shape[1] > 1600:
                    sc = 1600/disp.shape[1]
                    disp = cv2.resize(disp, (int(disp.shape[1]*sc), int(disp.shape[0]*sc)))
                cv2.imshow("Lane Detection Dashboard", disp)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    SHUTDOWN_FLAG.set()
                    break
            except Exception as e:
                logger.error(f"Display error: {e}")
                display_failed = True


# ============ DECISION FUNCTIONS ============

def stabilize_recommendation(desired, state, params, force_immediate_stay=False):
    """Stabilize recommendation to avoid flicker.

    - Holds the last stable decision until a new candidate is confirmed for N frames.
    - Allows immediate switch to STAY when safety-critical (e.g., cut-in risk).

    Parameters
    ----------
    desired : str
        Raw decision from rules: "LEFT" | "STAY" | "RIGHT".
    state : dict
        Mutable state dict with keys: stable, candidate, count, hold.
    params : dict
        Expects optional keys: SWITCH_CONFIRM_FRAMES, HOLD_FRAMES.
    force_immediate_stay : bool
        If True and desired=="STAY", bypass confirmation and switch now.
    """
    if state is None:
        state = {}
    if not state.get("stable"):
        state["stable"] = "STAY"
        state["candidate"] = None
        state["count"] = 0
        state["hold"] = 0

    stable = state.get("stable", "STAY")
    desired = desired if desired in ("LEFT", "STAY", "RIGHT") else "STAY"

    if force_immediate_stay and desired == "STAY":
        state["stable"] = "STAY"
        state["candidate"] = None
        state["count"] = 0
        state["hold"] = 0
        return "STAY"

    # Optional hold: once we recommend a lane change, keep it for a few frames
    # unless a safety-critical STAY is triggered.
    hold_frames = int(params.get("HOLD_FRAMES", 0) or 0)
    if stable in ("LEFT", "RIGHT") and desired == "STAY" and int(state.get("hold", 0) or 0) > 0:
        state["hold"] = int(state.get("hold", 0)) - 1
        return stable

    if desired == stable:
        state["candidate"] = None
        state["count"] = 0
        return stable

    # Candidate confirmation
    if state.get("candidate") != desired:
        state["candidate"] = desired
        state["count"] = 1
    else:
        state["count"] = int(state.get("count", 0) or 0) + 1

    confirm = int(params.get("SWITCH_CONFIRM_FRAMES", 8) or 8)
    if state["count"] >= max(1, confirm):
        state["stable"] = desired
        state["candidate"] = None
        state["count"] = 0
        state["hold"] = hold_frames if desired in ("LEFT", "RIGHT") else 0

    return state.get("stable", "STAY")

def lane_change_decision(objects, ego_offset, params, buffer, ego_position):
    """Berikan rekomendasi perpindahan lajur untuk ego: LEFT / STAY / RIGHT.

    Alur keputusan:
    - Cek risiko cut-in ke lajur ego berdasarkan prediksi BI-LSTM.
    - Tentukan kebutuhan overtaking dari kendaraan depan (jarak dekat + ego closing).
    - Evaluasi lajur kiri/kanan dengan aturan safety yang sama.
    - Pilih lajur dengan peningkatan jarak depan (front gap) terbaik jika memenuhi ambang.
    - Selain itu STAY.

    Catatan: kamera depan tidak bisa melihat kendaraan dari belakang secara utuh.
    Pengecekan "kendaraan lebih cepat dari belakang" hanya best-effort.
    """
    left, center, right = [], [], []
    for obj in objects:
        p = obj.get("position")
        if p == "center":
            center.append(obj)
        elif p == "left_side":
            left.append(obj)
        elif p == "right_side":
            right.append(obj)

    def nearest_front(objs):
        front = [o for o in objs if o.get("distance") is not None and float(o["distance"]) > 0]
        return min(front, key=lambda o: float(o["distance"])) if front else None

    front_c = nearest_front(center)
    front_l = nearest_front(left)
    front_r = nearest_front(right)

    def has_cutin_risk(objs, expected_class):
        thr = float(params.get("CUTIN_CONFIDENCE", 0.75))
        for o in objs:
            if o.get("lc_is_uncertain") is True:
                continue
            if o.get("lc_predicted_class") == expected_class and float(o.get("lc_confidence") or 0.0) >= thr:
                return True
        return False

    cutin_from_left  = has_cutin_risk(left,  expected_class=2)  # kiri -> kanan menuju ego
    cutin_from_right = has_cutin_risk(right, expected_class=1)  # kanan -> kiri menuju ego

    def min_abs_distance(objs):
        vals = []
        for o in objs:
            if o.get("distance") is None:
                continue
            try:
                vals.append(abs(float(o["distance"])))
            except Exception:
                continue
        return min(vals) if vals else None

    debug_info = {
        "ego_position": ego_position,
        "ego_offset": float(ego_offset),
        "cutin_from_left": bool(cutin_from_left),
        "cutin_from_right": bool(cutin_from_right),
        "n_left": int(len(left)),
        "n_center": int(len(center)),
        "n_right": int(len(right)),
        "min_abs_left": min_abs_distance(left),
        "min_abs_center": min_abs_distance(center),
        "min_abs_right": min_abs_distance(right),
    }

    force_immediate_stay = False
    if cutin_from_left or cutin_from_right:
        desired = "STAY"
        force_immediate_stay = True
    elif abs(float(ego_offset)) > float(params["EGO_CHANGE_THRESHOLD"]):
        desired = "STAY"
        force_immediate_stay = True
        debug_info["ego_unstable"] = True
    else:
        close_dist  = float(params.get("OVERTAKE_CLOSE_DIST", 25.0))
        closing_thr = float(params.get("OVERTAKE_CLOSING_MPS", 2.0))
        min_improve = float(params.get("MIN_IMPROVEMENT", 0.0))
        need_overtake = False
        if front_c is not None:
            d = float(front_c.get("distance") or np.inf)
            v = float(front_c.get("rel_speed") or 0.0)
            # rel_speed < 0 => jarak mengecil (ego closing) => kendaraan depan relatif lebih lambat
            need_overtake = (d <= close_dist) and (v <= -closing_thr)

        def is_danger(objs):
            dz = float(params["DANGER_ZONE"])
            for o in objs:
                if o.get("distance") is None:
                    continue
                if abs(float(o["distance"])) < dz:
                    return True
            return False

        def safe_front(front_obj):
            if front_obj is None:
                return np.inf
            return float(front_obj.get("distance") or np.inf)

        def rear_fast_risk(objs):
            rear_dist    = float(params.get("SAFE_REAR", 10.0))
            rear_closing = float(params.get("REAR_CLOSING_MPS", 5.0))
            for o in objs:
                d = o.get("distance")
                v = o.get("rel_speed")
                if d is None or v is None:
                    continue
                if float(d) <= rear_dist and float(v) <= -rear_closing:
                    return True
            return False

        left_safe = (
            ego_position != "LEFT_LANE"
            and (not is_danger(left))
            and safe_front(front_l) >= float(params["SAFE_FRONT"])
            and (not has_cutin_risk(left, expected_class=2))
            and (not rear_fast_risk(left))
        )
        right_safe = (
            ego_position != "RIGHT_LANE"
            and (not is_danger(right))
            and safe_front(front_r) >= float(params["SAFE_FRONT"])
            and (not has_cutin_risk(right, expected_class=1))
            and (not rear_fast_risk(right))
        )

        # Symmetric selection: choose the safer side with the best forward-gap improvement.
        # Improvement is measured against the current-lane nearest front vehicle.
        d_center = safe_front(front_c)
        d_left   = safe_front(front_l)
        d_right  = safe_front(front_r)

        improve_left  = d_left  - d_center
        improve_right = d_right - d_center

        cand_left  = left_safe and (improve_left >= min_improve)
        cand_right = right_safe and (improve_right >= min_improve)

        debug_info.update({
            "need_overtake": bool(need_overtake),
            "left_safe": bool(left_safe),
            "right_safe": bool(right_safe),
            "d_center": float(d_center) if np.isfinite(d_center) else None,
            "d_left": float(d_left) if np.isfinite(d_left) else None,
            "d_right": float(d_right) if np.isfinite(d_right) else None,
            "improve_left": float(improve_left) if np.isfinite(improve_left) else None,
            "improve_right": float(improve_right) if np.isfinite(improve_right) else None,
            "min_improvement": float(min_improve),
            "cand_left": bool(cand_left),
            "cand_right": bool(cand_right),
        })

        # If not overtaking, be conservative: only recommend a change when there's a clear improvement.
        if not need_overtake:
            if not (cand_left or cand_right):
                desired = "STAY"
            elif cand_left and not cand_right:
                desired = "LEFT"
            elif cand_right and not cand_left:
                desired = "RIGHT"
            else:
                # Both candidates: pick larger improvement; tie => STAY (avoid arbitrary bias).
                if improve_left > improve_right:
                    desired = "LEFT"
                elif improve_right > improve_left:
                    desired = "RIGHT"
                else:
                    desired = "STAY"
        else:
            # Overtake mode: allow either side if safe; prefer the side with larger forward gap.
            if not (left_safe or right_safe):
                desired = "STAY"
            elif left_safe and not right_safe:
                desired = "LEFT"
            elif right_safe and not left_safe:
                desired = "RIGHT"
            else:
                if d_left > d_right:
                    desired = "LEFT"
                elif d_right > d_left:
                    desired = "RIGHT"
                else:
                    desired = "STAY"

    debug_info["force_stay"] = bool(force_immediate_stay)
    debug_info["desired"] = desired
    return desired, force_immediate_stay, debug_info

def compute_ego_offset(left_line, right_line, frame_width, frame_height):
    if left_line is None or right_line is None:
        return 0.0
    y = int(frame_height*0.8)
    def gx(line):
        x1,y1,x2,y2 = line
        if y2==y1: return float(x1)
        return float(x1 + (y-y1)/(y2-y1)*(x2-x1))
    return float(frame_width)/2.0 - (gx(left_line)+gx(right_line))/2.0

def draw_recommendation(frame, decision):
    colors = {"LEFT":(255,0,255),"RIGHT":(0,165,255),"STAY":(0,255,0)}
    cv2.putText(frame, f"RECOMMENDATION: {decision}", (30,50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, colors.get(decision,(255,255,255)), 2)


def draw_decision_debug(frame, info, desired, stable, ego_position):
    if not info:
        return
    def fmt(x, digits=1):
        if x is None:
            return "None"
        try:
            return f"{float(x):.{digits}f}"
        except Exception:
            return str(x)

    lines = [
        f"desired={desired} stable={stable} ego={ego_position}",
        f"bev_suppress_right={info.get('suppressed_bev_right')}",
        f"rightmost={info.get('rightmost_evidence')} leftmost={info.get('leftmost_evidence')} yellowR={info.get('yellow_right')} edgeY R/L={info.get('yellow_edge_r')}/{info.get('yellow_edge_l')} edgeW R/L={info.get('white_edge_r')}/{info.get('white_edge_l')} extraR/L={info.get('extra_r')}/{info.get('extra_l')}",
        f"rx2={fmt(info.get('rx2'),0)} lx2={fmt(info.get('lx2'),0)} laneWpx={fmt(info.get('lane_width_px'),0)} outerRx={fmt(info.get('outer_rx2'),0)} outerLx={fmt(info.get('outer_lx2'),0)}",
        f"style R/L={info.get('right_style')}/{info.get('left_style')} outerStyle R/L={info.get('outer_r_style')}/{info.get('outer_l_style')} align R/L={info.get('align_r')}/{info.get('align_l')}",
        f"cutin L={info.get('cutin_from_left')} R={info.get('cutin_from_right')} force_stay={info.get('force_stay')}",
        f"safe L={info.get('left_safe')} R={info.get('right_safe')} cand L={info.get('cand_left')} R={info.get('cand_right')}",
        f"dC={fmt(info.get('d_center'))} dL={fmt(info.get('d_left'))} dR={fmt(info.get('d_right'))}",
        f"impL={fmt(info.get('improve_left'))} impR={fmt(info.get('improve_right'))} minImp={fmt(info.get('min_improvement'))}",
        f"need_overtake={info.get('need_overtake')} ego_offset_px={fmt(info.get('ego_offset'),0)}",
        f"objs L/C/R={info.get('n_left')}/{info.get('n_center')}/{info.get('n_right')} minAbsDist L/C/R={fmt(info.get('min_abs_left'))}/{fmt(info.get('min_abs_center'))}/{fmt(info.get('min_abs_right'))}",
    ]

    x = 30
    y0 = 80
    dy = 18
    for i, txt in enumerate(lines):
        y = y0 + i * dy
        cv2.putText(frame, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(frame, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)


# ============ MAIN PROCESSOR ============

class LaneOffsetProcessor:

    def __init__(self, video_path, output_dir):
        self.video_path  = video_path
        self.output_dir  = output_dir
        self.model       = None
        self.cap         = None
        self.async_writer = None
        self.csv_writer  = None
        self.decision_csv_writer = None
        self.perf_monitor = PerformanceMonitor()

        self.left_history  = []
        self.right_history = []
        self.last_known_boxes     = []
        self.consecutive_errors   = 0
        self.max_consecutive_errors = 10
        self.yolo_skip_frames     = YOLO_SKIP_FRAMES
        self.frame_counter        = 0
        self.last_yolo_results    = None

        self.stats = {'frames_processed':0, 'detections':0, 'offset_calculated':0}

        self.roi_mask      = None
        self.bev_template  = None
        self.combined_canvas = None
        self.roi_mask_lane = None
        self.lane_scale    = LANE_DOWNSCALE
        self.lane_scale_inv = 1.0/LANE_DOWNSCALE
        self.use_dashboard = DISPLAY_ENABLED or RECORDING_ENABLED

        # Recommendation stabilization state (prevents flicker)
        self.decision_buffer = {
            "stable": "STAY",
            "candidate": None,
            "count": 0,
            "hold": 0,
        }
        self._tracks         = {}
        self._next_track_id  = 1
        self.ego_position_state       = "CENTER"
        self._rightmost_true_streak   = 0
        self._rightmost_false_streak  = 0
        self._leftmost_true_streak    = 0
        self._leftmost_false_streak   = 0
        self._rightmost_last          = None
        self._rightmost_last_age      = 999
        self._leftmost_last           = None
        self._leftmost_last_age       = 999

        self.decision_params = {
            "SAFE_FRONT": 35, "DANGER_ZONE": 8,
            "MIN_IMPROVEMENT": 10, "EGO_CHANGE_THRESHOLD": 50,
            "CUTIN_CONFIDENCE": 0.75,
            "OVERTAKE_CLOSE_DIST": 25.0,
            "OVERTAKE_CLOSING_MPS": 2.0,
            # Ego lane-state stabilization
            "EGO_LOCK_FRAMES": 4,
            "EGO_UNLOCK_FRAMES": 12,
            "EGO_EVIDENCE_HOLD_FRAMES": 5,
            # Best-effort only: kamera depan tidak bisa lihat belakang secara penuh
            "SAFE_REAR": 10.0,
            "REAR_CLOSING_MPS": 5.0,
            # Stabilizer params
            "SWITCH_CONFIRM_FRAMES": 8,
            "HOLD_FRAMES": 15,
        }

        # [LSTM] Predictor dan state kedip
        self.lc_predictor   = LaneChangePredictor()
        self.blink_counter  = 0
        self.BLINK_INTERVAL = 5          # lebih cepat = lebih heboh
        self.blink_visible  = True
        self.blink_phase    = 0          # phase counter untuk multi-layer animasi

    def _cleanup_tracks(self, now_t):
        stale = [k for k,v in self._tracks.items() if now_t - v.get("t",now_t) > TRACK_STALE_SEC]
        for k in stale:
            self._tracks.pop(k, None)

    def _assign_track_id(self, cx, cy, now_t):
        best_id, best_d2 = None, None
        for tid, st in self._tracks.items():
            dx = float(cx)-float(st.get("cx",cx))
            dy = float(cy)-float(st.get("cy",cy))
            d2 = dx*dx+dy*dy
            if d2 <= TRACK_MATCH_MAX_PX**2 and (best_d2 is None or d2 < best_d2):
                best_d2, best_id = d2, tid
        if best_id is None:
            best_id = self._next_track_id
            self._next_track_id += 1
        return best_id, self._tracks.get(best_id)

    def _build_roi_masks(self, w, h):
        self.roi_mask = np.zeros((h,w), dtype=np.uint8)
        # Slightly wider ROI helps detect outer-lane/shoulder markings (rightmost/leftmost cases)
        pts = np.array([[(int(0.01*w),h),(int(0.99*w),h),(int(0.75*w),int(0.45*h)),(int(0.25*w),int(0.45*h))]], np.int32)
        cv2.fillPoly(self.roi_mask, pts, 255)
        lw = max(1,int(w*self.lane_scale)); lh = max(1,int(h*self.lane_scale))
        pts_l = np.array([[(int(0.01*lw),lh),(int(0.99*lw),lh),(int(0.75*lw),int(0.45*lh)),(int(0.25*lw),int(0.45*lh))]], np.int32)
        self.roi_mask_lane = np.zeros((lh,lw), dtype=np.uint8)
        cv2.fillPoly(self.roi_mask_lane, pts_l, 255)

    def find_working_codec(self, frame_size):
        # MP4 only (user request): try common MP4/H.264-ish FourCC first, then MPEG-4.
        # Note: availability depends on how OpenCV/FFmpeg was built on the machine.
        codecs = [
            ('avc1', '.mp4'),  # H.264 (common on macOS)
            ('H264', '.mp4'),
            ('X264', '.mp4'),
            ('mp4v', '.mp4'),
            ('FMP4', '.mp4'),
        ]
        td = os.path.join(self.output_dir,'codec_tests')
        os.makedirs(td, exist_ok=True)
        for cs, ext in codecs:
            try:
                fc = cv2.VideoWriter_fourcc(*cs)
                tp = os.path.join(td, f'test_{cs}{ext}')
                if test_video_codec(fc, self.fps, frame_size, tp):
                    return fc, ext
            except Exception:
                continue
        # Last-resort: still write .mp4 (even if codec probing failed).
        return cv2.VideoWriter_fourcc(*'mp4v'), '.mp4'

    def initialize(self):
        logger.info("Initializing...")

        # [LSTM] Load predictor
        logger.info("[LSTM] Loading lane change predictor...")
        self.lc_predictor.load()
        logger.info("[LSTM] Predictor ready.")

        # YOLO
        self.device = _resolve_yolo_device()
        self.model  = YOLO(YOLO_MODEL_PATH)
        if self.device:
            self.model.to(self.device)
        _maybe_enable_cudnn_benchmark()

        # Video
        if isinstance(self.video_path, str):
            source = self.video_path.strip()
            source_lower = source.lower()

            if source_lower.startswith('ac:'):
                # Assetto Corsa virtual cam (typically Windows-only)
                logger.info(f"Opening virtual cam index {VIRTUAL_CAM_INDEX}")
                if os.name == 'nt':
                    self.cap = cv2.VideoCapture(VIRTUAL_CAM_INDEX, cv2.CAP_DSHOW)
                    if not self.cap.isOpened():
                        try:
                            self.cap.release()
                        except Exception:
                            pass
                        self.cap = cv2.VideoCapture(VIRTUAL_CAM_INDEX)
                else:
                    self.cap = cv2.VideoCapture(VIRTUAL_CAM_INDEX)

            elif source_lower.startswith('cam:'):
                # Webcam index (Lane_Change.py style)
                _, idx_str = source.split(':', 1)
                cam_index = int(idx_str) if idx_str.strip().isdigit() else 0
                logger.info(f"Opening webcam index {cam_index}")
                if os.name == 'nt':
                    self.cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
                    if not self.cap.isOpened():
                        try:
                            self.cap.release()
                        except Exception:
                            pass
                        self.cap = cv2.VideoCapture(cam_index)
                else:
                    self.cap = cv2.VideoCapture(cam_index)

            else:
                # Video file path / stream URL
                self.cap = cv2.VideoCapture(source)
        else:
            self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open: {self.video_path}")

        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if self.fps == 0 or math.isnan(self.fps):
            self.fps = 30.0
        self.width  = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)  or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.orig_width, self.orig_height = self.width, self.height
        self.resize_scale = 1.0
        if not FORCE_NO_RESIZE and self.height >= 1080:
            th = 480
            self.resize_scale = float(th)/float(self.height)
            self.width  = int(self.width*self.resize_scale)
            self.height = th
        total = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self.total_frames = int(total) if total and total > 0 else 0

        self.stats_panel_height = 80
        self.target_bev_height  = self.height
        self.target_bev_width   = int(BEV_WIDTH*(self.target_bev_height/BEV_HEIGHT))
        dw = self.width + self.target_bev_width
        dh = self.height + self.stats_panel_height
        self.dashboard_width  = dw
        self.dashboard_height = dh

        if RECORDING_ENABLED:
            fc, ext = self.find_working_codec((dw, dh))
            pv = get_next_filename(os.path.join(self.output_dir,"preview_combined"), ext)
            self.async_writer = AsyncVideoWriter(pv, fc, self.fps, (dw, dh))

        csv_out = get_next_filename(os.path.join(self.output_dir,"detections"), ".csv")
        self.csv_writer = BatchCSVWriter(csv_out)

        # CSV terpisah untuk evaluasi modul rekomendasi (1 baris per frame).
        # Berisi keputusan final, keputusan mentah, status override, posisi ego,
        # dan ringkasan kondisi tiap lajur agar metrik kestabilan, distribusi
        # keputusan, dan frekuensi safety override bisa dihitung post-hoc.
        decision_csv_out = get_next_filename(os.path.join(self.output_dir,"decisions"), ".csv")
        self.decision_csv_writer = BatchCSVWriter(decision_csv_out)

        self._build_roi_masks(self.width, self.height)
        self.bev_template    = create_birdseye_view()
        self.combined_canvas = np.zeros((dh, dw, 3), dtype=np.uint8)
        logger.info("Initialization complete.")

    def process_frame(self, frame, frame_idx, current_fps=0.0):
        timestamp    = round(frame_idx/self.fps, 3)
        frame_height = frame.shape[0]
        objects      = []

        # [LSTM] Update kedip
        self.blink_counter += 1
        if self.blink_counter >= self.BLINK_INTERVAL:
            self.blink_counter = 0
            self.blink_visible = not self.blink_visible
            self.blink_phase   = (self.blink_phase + 1) % 4  # 4-phase untuk animasi lebih kaya

        should_run_yolo = (self.frame_counter % (self.yolo_skip_frames+1)) == 0
        self.frame_counter += 1

        # Lane detection
        lw = max(1, int(frame.shape[1]*self.lane_scale))
        lh = max(1, int(frame.shape[0]*self.lane_scale))
        lf = cv2.resize(frame, (lw,lh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(lf, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        edges = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH)
        if self.roi_mask_lane is None or self.roi_mask_lane.shape != (lh,lw):
            self._build_roi_masks(frame.shape[1], frame.shape[0])
        me = cv2.bitwise_and(edges, self.roi_mask_lane)
        # Rescale masked edges to full resolution for line-style (solid/dashed) analysis
        me_full = cv2.resize(me, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        lp = cv2.HoughLinesP(me, HOUGH_RHO, HOUGH_THETA, HOUGH_THRESH,
                              minLineLength=HOUGH_MIN_LINE_LEN, maxLineGap=HOUGH_MAX_LINE_GAP)

        left_lines, right_lines = [], []
        if lp is not None:
            for seg in lp:
                x1,y1,x2,y2 = seg[0]
                x1=int(x1*self.lane_scale_inv); y1=int(y1*self.lane_scale_inv)
                x2=int(x2*self.lane_scale_inv); y2=int(y2*self.lane_scale_inv)
                if x2==x1: continue
                s = (y2-y1)/(x2-x1)
                if not is_valid_slope(s): continue
                (left_lines if s<0 else right_lines).append((x1,y1,x2,y2))

        left_avg  = average_lane_lines(left_lines,  self.height, self.width, "left")
        right_avg = average_lane_lines(right_lines, self.height, self.width, "right")

        for la, hist in [(left_avg, 'left'), (right_avg, 'right')]:
            h = self.left_history if hist=='left' else self.right_history
            if la is not None:
                h.append(la)
                if len(h) > AVG_HISTORY: h.pop(0)
                setattr(self, f'{hist}_history', h)
        left_avg  = smooth_line(self.left_history)  or (self.left_history[-1]  if self.left_history  else None)
        right_avg = smooth_line(self.right_history) or (self.right_history[-1] if self.right_history else None)

        bev     = self.bev_template.copy()
        overlay = frame.copy()
        bev_ops = []   # (bev_x, bev_y, position, in_danger, track_id, lc_result)

        if left_avg:
            cv2.line(overlay, (left_avg[0],left_avg[1]), (left_avg[2],left_avg[3]), (0,255,0), 1)
        if right_avg:
            cv2.line(overlay, (right_avg[0],right_avg[1]), (right_avg[2],right_avg[3]), (0,255,0), 1)

        # YOLO -- pakai .track() agar track_id persistent antar frame
        # Ini kunci agar buffer LSTM bisa terisi 45 frame per kendaraan
        if should_run_yolo:
            try:
                res = self.model.track(
                    frame,
                    imgsz      = YOLO_IMGSZ,
                    half       = YOLO_HALF and self.device and self.device.startswith("cuda"),
                    device     = self.device if self.device else None,
                    classes    = [2, 3, 5, 7],
                    conf       = YOLO_CONF,
                    iou        = YOLO_IOU,
                    verbose    = False,
                    persist    = True,            # track_id konsisten antar frame
                    tracker    = "bytetrack.yaml" # ByteTrack lebih stabil dari BoT-SORT
                )
                if res[0].boxes is not None and len(res[0].boxes) > 0:
                    boxes       = res[0].boxes.xyxy.cpu().numpy()
                    confidences = res[0].boxes.conf.cpu().numpy()
                    class_ids   = res[0].boxes.cls.cpu().numpy().astype(int)
                    # Ekstrak track_id dari ByteTrack -- None jika tracker belum assign
                    if res[0].boxes.id is not None:
                        track_ids = res[0].boxes.id.cpu().numpy().astype(int).tolist()
                    else:
                        track_ids = [None] * len(boxes)
                    self.last_known_boxes   = (boxes, confidences, class_ids, track_ids)
                    self.last_yolo_results  = self.last_known_boxes
                    self.missed_frames      = 0
                    self.consecutive_errors = 0
                else:
                    self.missed_frames = getattr(self, 'missed_frames', 0) + 1
                    if self.last_known_boxes and self.missed_frames <= 6:
                        boxes, confidences, class_ids, track_ids = self.last_known_boxes
                    else:
                        boxes, confidences, class_ids, track_ids = [], [], [], []
                    self.last_yolo_results = (boxes, confidences, class_ids, track_ids)
            except Exception as e:
                self.consecutive_errors += 1
                logger.error(f"YOLO error frame {frame_idx}: {e}")
                if self.consecutive_errors > self.max_consecutive_errors:
                    raise
                boxes, confidences, class_ids, track_ids = (
                    self.last_known_boxes if self.last_known_boxes else ([], [], [], [])
                )
        else:
            boxes,confidences,class_ids,track_ids = (self.last_yolo_results or self.last_known_boxes or ([],[],[],[]))

        # --------------------------------------------------------
        # Loop deteksi
        # --------------------------------------------------------
        active_track_ids = set()
        lc_predictions   = {}

        for box, conf, cls_id, yolo_track_id in zip(boxes, confidences, class_ids, track_ids):
            if conf < YOLO_CONF: continue
            cn = self.model.names.get(cls_id, str(cls_id))
            if cn not in DETECT_CLASSES: continue
            self.stats['detections'] += 1

            x1,y1,x2,y2 = box
            cx = int((x1+x2)/2)
            cy = int(y2)
            lon_dist = calculate_longitudinal_distance(cy, frame_height)

            # Gunakan track_id dari ByteTrack jika tersedia,
            # fallback ke tracker internal untuk kendaraan yang belum di-assign
            self._cleanup_tracks(float(timestamp))
            if yolo_track_id is not None:
                tid = int(yolo_track_id)
                prev_track = self._tracks.get(tid)
            else:
                tid, prev_track = self._assign_track_id(cx, cy, float(timestamp))

            rel_speed = None
            if prev_track is not None and prev_track.get("dist") is not None and prev_track.get("t") is not None:
                dt = float(timestamp) - float(prev_track["t"])
                if dt > 1e-3:
                    rel_speed = (float(lon_dist) - float(prev_track["dist"])) / dt

            active_track_ids.add(tid)

            offset_data = None
            if left_avg is not None and right_avg is not None:
                yref = int(self.height*0.8)
                def gx(line):
                    x1l,y1l,x2l,y2l=line
                    if y2l==y1l: return float(x1l)
                    return float(x1l+(yref-y1l)/(y2l-y1l)*(x2l-x1l))
                lx_r = gx(left_avg); rx_r = gx(right_avg)
                lw_lane = rx_r - lx_r
                if not np.isfinite(lw_lane): continue
                if lw_lane <= LANE_WIDTH_MIN_PX or lw_lane >= self.width*LANE_WIDTH_MAX_FRAC: continue
                if cx < lx_r-lw_lane or cx > rx_r+lw_lane: continue

                offset_data = calculate_lateral_offset(cx, cy, left_avg, right_avg)

                # Filter oncoming
                if FILTER_ONCOMING and offset_data is not None:
                    pd_dist = prev_track.get("dist") if prev_track else None
                    pd_t    = prev_track.get("t")    if prev_track else None
                    if pd_dist is not None and pd_t is not None:
                        dt = float(timestamp)-float(pd_t)
                        if dt > 1e-3:
                            cs = (float(pd_dist)-float(lon_dist))/dt
                            ln = float(abs(offset_data.get("offset_normalized",0)))
                            nc = offset_data.get("position")!="center" or ln>=ONCOMING_LATERAL_NORM_MIN
                            if cs >= ONCOMING_CLOSING_SPEED_MPS and nc:
                                self._tracks[tid] = {"cx":cx,"cy":cy,"t":float(timestamp),"dist":float(lon_dist)}
                                continue

                if FILTER_ONCOMING:
                    self._tracks[tid] = {"cx":cx,"cy":cy,"t":float(timestamp),"dist":float(lon_dist)}

                if offset_data is not None:
                    self.stats['offset_calculated'] += 1
                    objects.append({
                        "track_id": int(tid),
                        "position": offset_data['position'],
                        "distance": float(lon_dist),
                        "rel_speed": float(rel_speed) if rel_speed is not None else None,
                        "lc_predicted_class": None,
                        "lc_confidence": None,
                        "lc_is_uncertain": None,
                    })

            # Update track history unconditionally (for rel_speed / closing speed)
            self._tracks[tid] = {"cx": cx, "cy": cy, "t": float(timestamp), "dist": float(lon_dist)}

            # [LSTM] Update buffer dan prediksi
            od = offset_data
            lc_result = self.lc_predictor.update_and_predict(
                track_id                = int(tid),
                offset_normalized       = od['offset_normalized'] if od else None,
                lane_width_px           = od['lane_width_px']     if od else None,
                longitudinal_distance_m = lon_dist,
                timestamp               = timestamp,
            )
            if lc_result:
                lc_predictions[tid] = lc_result

            # Attach BI-LSTM prediction to the latest decision-object for this track
            if lc_result is not None and objects:
                try:
                    if objects[-1].get("track_id") == int(tid):
                        objects[-1]["lc_predicted_class"] = lc_result.get("predicted_class")
                        objects[-1]["lc_confidence"] = lc_result.get("confidence")
                        objects[-1]["lc_is_uncertain"] = lc_result.get("is_uncertain")
                except Exception:
                    pass

            # BEV op -- dikumpulkan dulu, digambar setelah highlight
            if od is not None and abs(od['offset_m']) <= 5.0:
                bx, by = map_to_birdseye(cx, cy, od['offset_normalized'], self.height, od['position'])
                in_d   = by > (BEV_HEIGHT - BEV_DANGER_ZONE)
                bev_ops.append((bx, by, od['position'], in_d, tid, lc_predictions.get(tid)))

            # Visualisasi bounding box
            lc_r = lc_predictions.get(tid)
            if lc_r and not lc_r['is_uncertain'] and lc_r['predicted_class'] != 0:
                box_color = LABEL_COLORS[lc_r['predicted_class']]
            elif od:
                box_color = {'center':(0,255,0),'right_side':(0,165,255),'left_side':(255,0,255)}.get(od['position'],(128,128,128))
            else:
                box_color = (128,128,128)

            cv2.rectangle(overlay, (int(x1),int(y1)), (int(x2),int(y2)), box_color, 2)
            cv2.circle(overlay, (cx,cy), 5, (0,0,255), -1)

            # Track ID di pojok kiri atas bounding box
            id_text = f"ID:{tid}"
            (tw_id, th_id), _ = cv2.getTextSize(id_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            ty_id = max(th_id + 4, int(y1) - 2)
            cv2.rectangle(overlay, (int(x1), ty_id - th_id - 3),
                          (int(x1) + tw_id + 4, ty_id + 2), (0,0,0), -1)
            cv2.putText(overlay, id_text, (int(x1)+2, ty_id),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

            # [LSTM] Label prediksi di atas bounding box
            if lc_r and not lc_r['is_uncertain']:
                lt = f"{lc_r['predicted_label']} {lc_r['confidence']:.0%}"
                (tw,th),_ = cv2.getTextSize(lt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                tx = int(x1); ty = max(20, int(y1)-25)
                cv2.rectangle(overlay, (tx, ty-th-4), (tx+tw+4, ty+2), (0,0,0), -1)
                cv2.putText(overlay, lt, (tx+2,ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1)

            # Info lat/lon
            if od:
                cv2.putText(overlay, f"Lat:{od['offset_m']:+.2f}m", (cx+10,cy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
                cv2.putText(overlay, f"Lon:{lon_dist:.1f}m",         (cx+10,cy-28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,255),   1)
                cv2.putText(overlay, od['position'],                  (cx+10,cy-46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color,     1)
            else:
                cv2.putText(overlay, f"Lon:{lon_dist:.1f}m", (cx+10,cy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,255), 1)
                cv2.putText(overlay, "Lat: N/A",              (cx+10,cy-28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)

            # CSV
            row = {
                "frame":int(frame_idx),"timestamp":float(timestamp),"fps":round(current_fps,2),
                "track_id":int(tid),"class":cn,"conf":float(conf),
                "x1":int(x1),"y1":int(y1),"x2":int(x2),"y2":int(y2),
                "cx":int(cx),"cy":int(cy),"longitudinal_distance_m":round(lon_dist,2),
                # [LSTM] kolom prediksi
                "lc_predicted_class" : lc_r['predicted_class']  if lc_r else None,
                "lc_predicted_label" : lc_r['predicted_label']  if lc_r else None,
                "lc_confidence"      : lc_r['confidence']        if lc_r else None,
                "lc_is_uncertain"    : lc_r['is_uncertain']      if lc_r else None,
                "lc_frames_buffered" : lc_r['frames_buffered']   if lc_r else None,
            }
            if od:
                row.update({"lane_left_x":od['lane_left_x'],"lane_right_x":od['lane_right_x'],
                            "lane_center_x":od['lane_center_x'],"lane_width_px":od['lane_width_px'],
                            "offset_px":od['offset_px'],"offset_m":od['offset_m'],
                            "offset_normalized":od['offset_normalized'],"position":od['position']})
            else:
                row.update({k:None for k in ["lane_left_x","lane_right_x","lane_center_x","lane_width_px",
                                              "offset_px","offset_m","offset_normalized","position"]})
            self.csv_writer.add_row(row)

        # [LSTM] Cleanup buffer SETELAH loop selesai (fix bug track 187)
        self.lc_predictor.cleanup_stale_tracks(active_track_ids)

        # Ego position & recommendation
        ego_offset = compute_ego_offset(left_avg, right_avg, self.width, self.height)

        # (Blok deteksi posisi ego identik dengan aslinya -- dikopi langsung)
        rightmost_evidence = None
        leftmost_evidence  = None
        if left_avg is not None and right_avg is not None:
            yref = int(self.height*0.8)
            def gx2(line):
                x1l,y1l,x2l,y2l=line
                if y2l==y1l: return float(x1l)
                return float(x1l+(yref-y1l)/(y2l-y1l)*(x2l-x1l))
            lx2 = gx2(left_avg); rx2 = gx2(right_avg)
            if rx2 < lx2: lx2,rx2 = rx2,lx2
            lw2 = rx2-lx2
            lw_valid = 40 <= lw2 <= self.width*0.9
            yellow_right = detect_yellow_on_right_lane(frame, right_avg, self.height)
            yellow_edge_r = detect_yellow_on_edge(frame, side="right", frame_height=self.height)
            yellow_edge_l = detect_yellow_on_edge(frame, side="left",  frame_height=self.height)
            white_edge_r  = detect_white_on_edge(frame, side="right", frame_height=self.height)
            white_edge_l  = detect_white_on_edge(frame, side="left",  frame_height=self.height)

            # Solid/dashed + outer boundary inference from Hough segments
            outer_r = select_outer_boundary_from_segments(right_lines, side="right", yref=yref, edge_img=me_full)
            outer_l = select_outer_boundary_from_segments(left_lines,  side="left",  yref=yref, edge_img=me_full)

            right_style = classify_line_style_from_edges(right_avg, me_full)
            left_style  = classify_line_style_from_edges(left_avg,  me_full)
            extra_r, extra_l = None, None
            if lw_valid:
                # Detect additional lane markings beyond the current lane boundaries.
                # Use ALL line segments and a less aggressive threshold to reduce false RIGHT_LANE locks.
                all_segs = (left_lines or []) + (right_lines or [])
                rth = rx2 + 0.35*lw2
                lth = lx2 - 0.35*lw2
                rh = sum(1 for s in all_segs if (get_x_at_y((*s[:2],*s[2:]), yref) or -1e9) > rth)
                lh2= sum(1 for s in all_segs if (get_x_at_y((*s[:2],*s[2:]), yref) or  1e9) < lth)
                extra_r = rh >= 2
                extra_l = lh2 >= 2
            if lw_valid:
                # If we can detect an outer boundary, decide rightmost/leftmost by alignment:
                # In the rightmost lane, right_avg should align with the outer boundary (often solid).
                tol = 0.25 * float(lw2)
                if outer_r is not None and outer_r.get("x") is not None and outer_r.get("style") == "solid":
                    align_r = abs(float(rx2) - float(outer_r["x"])) <= tol
                    if align_r and (yellow_right or yellow_edge_r or white_edge_r or float(outer_r["x"]) >= self.width*0.92):
                        rightmost_evidence = True
                    elif not align_r:
                        rightmost_evidence = False

                if outer_l is not None and outer_l.get("x") is not None and outer_l.get("style") == "solid":
                    align_l = abs(float(lx2) - float(outer_l["x"])) <= tol
                    if align_l and (yellow_edge_l or white_edge_l or float(outer_l["x"]) <= self.width*0.08):
                        leftmost_evidence = True
                    elif not align_l:
                        leftmost_evidence = False

                if extra_r is True:
                    rightmost_evidence = False
                elif (rightmost_evidence is None) and (yellow_right or yellow_edge_r or white_edge_r):
                    rightmost_evidence = True
                rm_r = (self.width-rx2)/lw2 if lw2>0 else 1
                lm_l = lx2/lw2 if lw2>0 else 1
                if rightmost_evidence is None:
                    rightmost_evidence = rm_r<=0.20 or rx2>=self.width*0.94
                if leftmost_evidence is None:
                    leftmost_evidence  = (lm_l<=0.20 or lx2<=self.width*0.06 or yellow_edge_l or white_edge_l)
            else:
                if extra_r is False or yellow_right or yellow_edge_r or white_edge_r: rightmost_evidence = True
                elif extra_r is True: rightmost_evidence = False

        # Counter-evidence from detections: if we can see vehicles on the side,
        # that strongly suggests there IS an adjacent lane.
        # Apply this BEFORE streak/lock logic to avoid false RIGHT_LANE/LEFT_LANE when markings are occluded.
        if any((o.get("position") == "right_side") for o in objects):
            rightmost_evidence = False
        if any((o.get("position") == "left_side") for o in objects):
            leftmost_evidence = False

        # Evidence hold: if evidence momentarily disappears (None), reuse the last non-None value
        # for a few frames to prevent ego lane-state flicker.
        hold_n = int(self.decision_params.get("EGO_EVIDENCE_HOLD_FRAMES", 5) or 5)
        if rightmost_evidence is None:
            if self._rightmost_last is not None and int(self._rightmost_last_age) < hold_n:
                rightmost_evidence = self._rightmost_last
                self._rightmost_last_age += 1
        else:
            self._rightmost_last = bool(rightmost_evidence)
            self._rightmost_last_age = 0

        if leftmost_evidence is None:
            if self._leftmost_last is not None and int(self._leftmost_last_age) < hold_n:
                leftmost_evidence = self._leftmost_last
                self._leftmost_last_age += 1
        else:
            self._leftmost_last = bool(leftmost_evidence)
            self._leftmost_last_age = 0

        LOCK_F = int(self.decision_params.get("EGO_LOCK_FRAMES", 4) or 4)
        UNLOCK_F = int(self.decision_params.get("EGO_UNLOCK_FRAMES", 12) or 12)
        if rightmost_evidence is True:
            self._rightmost_true_streak  += 1; self._rightmost_false_streak = 0
        elif rightmost_evidence is False:
            self._rightmost_false_streak += 1; self._rightmost_true_streak  = 0
        if leftmost_evidence is True:
            self._leftmost_true_streak  += 1; self._leftmost_false_streak = 0
        elif leftmost_evidence is False:
            self._leftmost_false_streak += 1; self._leftmost_true_streak  = 0

        if self.ego_position_state == "RIGHT_LANE":
            if rightmost_evidence is False and self._rightmost_false_streak >= UNLOCK_F:
                self.ego_position_state = "CENTER"
        else:
            if rightmost_evidence is True and self._rightmost_true_streak >= LOCK_F:
                self.ego_position_state = "RIGHT_LANE"
        if self.ego_position_state == "LEFT_LANE":
            if leftmost_evidence is False and self._leftmost_false_streak >= UNLOCK_F:
                self.ego_position_state = "CENTER"
        else:
            if leftmost_evidence is True and self._leftmost_true_streak >= LOCK_F:
                self.ego_position_state = "LEFT_LANE"
        if rightmost_evidence is True and leftmost_evidence is True:
            self.ego_position_state = "CENTER"

        ego_position = self.ego_position_state

        # If ego is already in the rightmost lane, suppress right-side objects on BEV.
        # This is a visualization-only filter (does not change decision logic or CSV).
        suppressed_bev_right = 0
        if ego_position == "RIGHT_LANE" and bev_ops:
            before = len(bev_ops)
            bev_ops = [op for op in bev_ops if op[2] != "right_side"]
            suppressed_bev_right = before - len(bev_ops)

        desired, force_stay, decision_debug = lane_change_decision(objects, ego_offset, self.decision_params, self.decision_buffer, ego_position)
        decision = stabilize_recommendation(desired, self.decision_buffer, self.decision_params, force_immediate_stay=force_stay)
        if decision=="RIGHT" and (ego_position=="RIGHT_LANE"):
            decision = "STAY"
        if decision=="LEFT" and (ego_position=="LEFT_LANE"):
            decision = "STAY"

        # ------------------------------------------------------------------
        # Logging keputusan per frame (untuk evaluasi modul rekomendasi).
        # Menulis 1 baris ringkas berisi:
        #   - desired   : keputusan mentah dari rules (sebelum stabilisasi)
        #   - decision  : keputusan final setelah stabilisasi + validasi ego
        #   - force_stay: True kalau jalur safety override aktif (cut-in / ego
        #                 tidak stabil) -- bukti pemanfaatan prediksi BI-LSTM
        #   - ego_position, ego_offset_px : konteks posisi ego saat keputusan
        #   - cutin_*, need_overtake, *_safe, cand_*, d_*, improve_* :
        #     ringkasan kondisi lajur agar analisis post-hoc tidak perlu
        #     menghitung ulang dari detections CSV
        #   - stable/candidate/count/hold : state stabilisasi (untuk grafik
        #     transisi keputusan dan analisis flicker)
        # ------------------------------------------------------------------
        try:
            dbg = decision_debug or {}
            decision_row = {
                "frame"            : int(frame_idx),
                "timestamp"        : float(timestamp),
                "fps"              : round(float(current_fps), 2),
                "desired"          : desired,
                "decision"         : decision,
                "force_stay"       : bool(force_stay),
                "ego_position"     : ego_position,
                "ego_offset_px"    : round(float(ego_offset), 2),
                "n_left"           : int(dbg.get("n_left", 0) or 0),
                "n_center"         : int(dbg.get("n_center", 0) or 0),
                "n_right"          : int(dbg.get("n_right", 0) or 0),
                "cutin_from_left"  : bool(dbg.get("cutin_from_left", False)),
                "cutin_from_right" : bool(dbg.get("cutin_from_right", False)),
                "need_overtake"    : bool(dbg.get("need_overtake", False)),
                "left_safe"        : bool(dbg.get("left_safe", False)),
                "right_safe"       : bool(dbg.get("right_safe", False)),
                "cand_left"        : bool(dbg.get("cand_left", False)),
                "cand_right"       : bool(dbg.get("cand_right", False)),
                "d_center"         : dbg.get("d_center"),
                "d_left"           : dbg.get("d_left"),
                "d_right"          : dbg.get("d_right"),
                "improve_left"     : dbg.get("improve_left"),
                "improve_right"    : dbg.get("improve_right"),
                "min_improvement"  : dbg.get("min_improvement"),
                "rightmost_evidence": rightmost_evidence if 'rightmost_evidence' in locals() else None,
                "leftmost_evidence" : leftmost_evidence  if 'leftmost_evidence'  in locals() else None,
                "stable"           : self.decision_buffer.get("stable"),
                "candidate"        : self.decision_buffer.get("candidate"),
                "confirm_count"    : int(self.decision_buffer.get("count", 0) or 0),
                "hold"             : int(self.decision_buffer.get("hold", 0) or 0),
            }
            if self.decision_csv_writer is not None:
                self.decision_csv_writer.add_row(decision_row)
        except Exception as e:
            logger.error(f"Decision logging error frame {frame_idx}: {e}")

        # BEV: highlight dulu, baru gambar kendaraan (dengan info LSTM)
        apply_bev_recommendation_highlight(bev, decision)
        for bx, by, pos, ind, btid, blc in bev_ops:
            draw_vehicle_on_birdseye(
                bev, bx, by, pos, in_danger_zone=ind,
                lc_class      = blc['predicted_class'] if blc else None,
                lc_confidence = blc['confidence']       if blc else 0.0,
                blink_visible = self.blink_visible,
                blink_phase   = self.blink_phase,
                track_id      = btid,
            )

        draw_recommendation(overlay, decision)
        if DEBUG_DECISION:
            try:
                if decision_debug is not None:
                    decision_debug.update({
                        "suppressed_bev_right": int(suppressed_bev_right),
                        "rightmost_evidence": rightmost_evidence,
                        "leftmost_evidence": leftmost_evidence,
                        "yellow_right": bool(yellow_right) if 'yellow_right' in locals() else None,
                        "yellow_edge_r": bool(yellow_edge_r) if 'yellow_edge_r' in locals() else None,
                        "yellow_edge_l": bool(yellow_edge_l) if 'yellow_edge_l' in locals() else None,
                        "white_edge_r": bool(white_edge_r) if 'white_edge_r' in locals() else None,
                        "white_edge_l": bool(white_edge_l) if 'white_edge_l' in locals() else None,
                        "lane_width_px": float(lw2) if 'lw2' in locals() else None,
                        "rx2": float(rx2) if 'rx2' in locals() else None,
                        "lx2": float(lx2) if 'lx2' in locals() else None,
                        "right_style": (right_style.get('style') if 'right_style' in locals() and right_style else None),
                        "left_style": (left_style.get('style') if 'left_style' in locals() and left_style else None),
                        "outer_rx2": (float(outer_r.get('x')) if 'outer_r' in locals() and outer_r and outer_r.get('x') is not None else None),
                        "outer_lx2": (float(outer_l.get('x')) if 'outer_l' in locals() and outer_l and outer_l.get('x') is not None else None),
                        "outer_r_style": (outer_r.get('style') if 'outer_r' in locals() and outer_r else None),
                        "outer_l_style": (outer_l.get('style') if 'outer_l' in locals() and outer_l else None),
                        "align_r": (abs(float(rx2)-float(outer_r.get('x'))) <= 0.25*float(lw2) if 'outer_r' in locals() and outer_r and outer_r.get('x') is not None and 'lw2' in locals() and lw2 else None),
                        "align_l": (abs(float(lx2)-float(outer_l.get('x'))) <= 0.25*float(lw2) if 'outer_l' in locals() and outer_l and outer_l.get('x') is not None and 'lw2' in locals() and lw2 else None),
                        "extra_r": extra_r if 'extra_r' in locals() else None,
                        "extra_l": extra_l if 'extra_l' in locals() else None,
                    })
            except Exception:
                pass
            draw_decision_debug(
                overlay,
                decision_debug,
                desired=desired,
                stable=self.decision_buffer.get("stable", decision),
                ego_position=ego_position,
            )

        # Dashboard
        avg_fps       = self.perf_monitor.get_average_fps()
        lane_detected = left_avg is not None and right_avg is not None
        det_count     = len(boxes) if boxes is not None else 0

        if not self.use_dashboard:
            return overlay, overlay, bev

        self.combined_canvas[:] = 0
        self.combined_canvas[0:self.height, 0:self.width] = overlay
        bev_s = cv2.resize(bev, (self.target_bev_width, self.height))
        self.combined_canvas[0:self.height, self.width:self.width+self.target_bev_width] = bev_s
        cv2.line(self.combined_canvas, (self.width,0), (self.width,self.height), (80,80,80), 1)

        sy = self.height
        cv2.line(self.combined_canvas, (0,sy), (self.dashboard_width,sy), (80,80,80), 1)
        cv2.rectangle(self.combined_canvas, (0,sy), (self.dashboard_width,self.dashboard_height), (25,25,25), -1)

        W  = self.dashboard_width
        sw = W//4   # 4 section
        ty = sy+50
        dv = (60,60,60); mg = 15

        def stat(label, value, x, color=(200,200,200)):
            cv2.putText(self.combined_canvas, label, (x+20,sy+25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,150,150), 1)
            cv2.putText(self.combined_canvas, str(value), (x+20,ty), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 1)

        fc = (0,255,255) if avg_fps>=25 else (0,165,255) if avg_fps>=15 else (0,0,255)
        stat("FPS",      f"{avg_fps:.1f}",                     0,     fc)
        cv2.line(self.combined_canvas,(sw,sy+mg),(sw,self.dashboard_height-mg),dv,1)
        stat("LANES",    "OK" if lane_detected else "LOST",    sw,    (0,255,0) if lane_detected else (0,0,255))
        cv2.line(self.combined_canvas,(sw*2,sy+mg),(sw*2,self.dashboard_height-mg),dv,1)
        stat("VEHICLES", str(det_count),                        sw*2,  (200,200,200))
        cv2.line(self.combined_canvas,(sw*3,sy+mg),(sw*3,self.dashboard_height-mg),dv,1)
        # [LSTM] Panel ke-4: jumlah lane change alert
        n_alert = sum(1 for r in lc_predictions.values() if r and r['predicted_class']!=0 and not r['is_uncertain'])
        ac = (0,100,255) if n_alert>0 else (100,200,100)
        stat("LC ALERT", f"{n_alert} vehicle(s)", sw*3, ac)

        return self.combined_canvas, overlay, bev

    def run(self):
        logger.info("Starting pipeline...")
        SHUTDOWN_FLAG.clear()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        reader = threading.Thread(target=frame_reader,     args=(self.cap, FRAME_QUEUE), daemon=True)
        proc_t = threading.Thread(target=processor_thread, args=(self, FRAME_QUEUE, RESULT_QUEUE), daemon=True)
        reader.start(); proc_t.start()
        try:
            consume_results_main_thread(RESULT_QUEUE, self.async_writer)
        except KeyboardInterrupt:
            SHUTDOWN_FLAG.set()
        SHUTDOWN_FLAG.set()
        try:
            reader.join(timeout=2); proc_t.join(timeout=2)
        except Exception:
            pass
        self._drain_queues()
        self.cleanup()

    def _drain_queues(self):
        for q in [FRAME_QUEUE, RESULT_QUEUE]:
            while not q.empty():
                try: q.get_nowait()
                except: break

    def cleanup(self):
        if self.cap:          self.cap.release()
        if self.async_writer: self.async_writer.release()
        if self.csv_writer:   self.csv_writer.close()
        if self.decision_csv_writer: self.decision_csv_writer.close()
        cv2.destroyAllWindows()
        logger.info(f"Done. Detections: {self.stats['detections']} | FPS avg: {self.perf_monitor.get_average_fps():.2f}")


# ============ MAIN ============

def main():
    global DISPLAY_ENABLED, DEFAULT_AC_FPS, RECORDING_ENABLED, YOLO_SKIP_FRAMES, VIRTUAL_CAM_INDEX, FORCE_NO_RESIZE, DEBUG_DECISION, FLIP_CAMERA

    p = argparse.ArgumentParser(description="Lane offset processor (webcam or video file)")
    p.add_argument('--source',        '-s', default=VIDEO_PATH,
                   help='Video file path, "webcam", or "cam[:index]"')
    p.add_argument('--title',         '-t', default='Assetto Corsa')
    p.add_argument('--ac-fps',        type=int, default=DEFAULT_AC_FPS)
    p.add_argument('--virtual-index', type=int, default=VIRTUAL_CAM_INDEX)
    p.add_argument('--no-resize',     action='store_true', help='Do not downscale high-res inputs (preserve original resolution/aspect)')
    p.add_argument('--yolo-skip',     type=int, default=0, help='Skip N frames between YOLO detections (0=no skip, 1=every other, 2=every third, etc.)')
    p.add_argument('--no-display',    action='store_true', help='Disable display windows')
    p.add_argument('--no-record',     action='store_true', help='Disable video recording (CSV only)')
    p.add_argument('--flip',          action='store_true', help='Flip camera 180 degrees (upside down)')
    p.add_argument('--debug',         action='store_true', help='Enable debug logging')
    p.add_argument('--debug-decision', action='store_true', help='Show decision debug overlay (LEFT/RIGHT/STAY reasons)')
    args = p.parse_args()

    DISPLAY_ENABLED   = not args.no_display
    RECORDING_ENABLED = not args.no_record
    DEFAULT_AC_FPS    = int(args.ac_fps)
    VIRTUAL_CAM_INDEX = int(args.virtual_index)
    FORCE_NO_RESIZE   = bool(args.no_resize)
    FLIP_CAMERA       = bool(args.flip)
    YOLO_SKIP_FRAMES  = max(0, int(args.yolo_skip))
    DEBUG_DECISION    = bool(args.debug_decision or args.debug)
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    source = str(args.source)
    if source.lower() == 'ac':
        source = f"ac:{args.title}"
    else:
        source = normalize_source(source)

    try:
        proc = LaneOffsetProcessor(source, OUTPUT_DIR)
        proc.initialize()
        proc.run()
    except Exception as e:
        logger.error(f"Fatal: {e}", exc_info=True)
        return 1
    return 0

if __name__ == "__main__":
    exit(main())
