"""
lane_change_predictor.py
========================
Modul integrasi BI-LSTM lane change predictor ke dalam simulasi.py.

Cara pakai:
    1. Taruh file ini satu folder dengan simulasi.py
    2. Taruh folder outputs_v3/ (berisi best_model.pt dan model_config.json)
       satu folder dengan simulasi.py
    3. Ikuti instruksi di bawah untuk modifikasi simulasi.py (SECTION A-D)

Tidak ada dependensi baru yang perlu diinstall -- hanya torch dan numpy
yang sudah ada di environment kamu.
"""

import json
import numpy as np
from collections import deque
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# KONFIGURASI
# ============================================================

_THIS_DIR = Path(__file__).resolve().parent

# Resolve paths relative to this module's folder so the script can be executed
# from any working directory (e.g., project root).
MODEL_PT_PATH     = str((_THIS_DIR / "outputs_v4b" / "model" / "best_model.pt").resolve())
MODEL_CONFIG_PATH = str((_THIS_DIR / "outputs_v4b" / "model" / "model_config.json").resolve())

CONFIDENCE_THRESHOLD     = 0.70
# Threshold dari threshold tuning bilstm_lane_change_v4b.ipynb
LURUS_THRESHOLD          = 0.8   # konser5vatif untuk deployment (optimal test = 0.5)
KIRI_THRESHOLD           = 1.5
KANAN_THRESHOLD          = 1.5
MIN_FRAMES_FOR_PREDICTION = 50   # diturunkan dari 45 -- buffer lebih cepat terisi

# Deteksi "lane change selesai" dan suppression
# Jika offset berubah lebih dari threshold ini dalam N frame terakhir
# -> kendaraan dianggap sudah selesai pindah lajur -> sembunyikan prediksi
LC_COMPLETED_OFFSET_DELTA = 0.8   # perubahan offset total yang dianggap "sudah pindah"
LC_COMPLETED_WINDOW       = 30    # cek perubahan offset dalam N frame terakhir di buffer
LC_SUPPRESSION_FRAMES     = 60    # setelah LC selesai terdeteksi, tahan prediksi N frame
PREDICTION_SMOOTHING_FRAMES = 5

# ============================================================
# SCALER STATS -- direkonstruksi dari master_labeled_features.csv
#
# Harus IDENTIK dengan StandardScaler yang difit saat training.
# Rumus: scaled = clip(x, lo, hi) lalu (x - mean) / std
# ============================================================
# Scaler stats dari preprocessing_pipeline_v3.ipynb (dataset v4, model v4b)
SCALER_STATS = {
    'offset_normalized'      : {'mean': -0.538654, 'std': 4.135218},
    'velocity'               : {'mean': -0.055439, 'std': 0.642016},
    'acceleration'           : {'mean':  0.044965, 'std': 7.42828},
    'lane_width_px'          : {'mean': 107.89569, 'std': 60.956417},
    'longitudinal_distance_m': {'mean':  4.195054, 'std': 1.092755},
}

# Clip sebelum scaling (mean ± 3*std dari training)
# Clip ranges dari preprocessing_pipeline_v3.ipynb (dataset v4, model v4b)
CLIP_RANGES = {
    'offset_normalized'      : (-13.8838,  12.8066),
    'velocity'               : ( -2.5016,   2.3907),
    'acceleration'           : (-28.8076,  28.9305),
    'lane_width_px'          : (40.0,     318.5097),
    'longitudinal_distance_m': (  0.7986,   7.5032),
}

# Filter input: frame dengan nilai di luar ini dilewati (tidak masuk buffer)
VALID_LANE_WIDTH_MIN = 40    # px
VALID_OFFSET_ABS_MAX = 10.0  # nilai raw sebelum scaling

# Label
LABEL_MAP = {0: "Lurus", 1: "Pindah Kiri", 2: "Pindah Kanan"}

# Warna overlay di frame untuk masing-masing prediksi (BGR)
LABEL_COLORS = {
    0: (0,   255,  0),    # Hijau  -- Lurus
    1: (255,  0,  255),   # Magenta -- Pindah Kiri
    2: (0,   165, 255),   # Oranye  -- Pindah Kanan
}


# ============================================================
# FUNGSI SCALING
# ============================================================

def scale_features(offset_normalized, velocity, acceleration,
                   lane_width_px, longitudinal_distance_m):
    """
    Terapkan clip + StandardScaler yang sama dengan preprocessing training.
    Mengembalikan list 5 nilai yang sudah di-scale, siap masuk buffer LSTM.
    """
    raw = {
        'offset_normalized'      : offset_normalized,
        'velocity'               : velocity,
        'acceleration'           : acceleration,
        'lane_width_px'          : lane_width_px,
        'longitudinal_distance_m': longitudinal_distance_m,
    }

    scaled = []
    for feat in ['offset_normalized', 'velocity', 'acceleration',
                 'lane_width_px', 'longitudinal_distance_m']:
        val  = float(raw[feat])
        lo, hi = CLIP_RANGES[feat]
        val  = max(lo, min(hi, val))              # clip ke range training
        val  = (val - SCALER_STATS[feat]['mean']) / SCALER_STATS[feat]['std']  # standardize
        scaled.append(val)

    return scaled   # [offset_scaled, vel_scaled, acc_scaled, lane_scaled, dist_scaled]



class BiLSTMv3(nn.Module):
    def __init__(self, input_size=5, hidden1=64, hidden2=32,
                 num_classes=3, dropout=0.4):
        super().__init__()
        self.lstm1  = nn.LSTM(input_size, hidden1, batch_first=True, bidirectional=True)
        self.norm1  = nn.LayerNorm(hidden1 * 2)
        self.drop1  = nn.Dropout(dropout)
        self.lstm2  = nn.LSTM(hidden1 * 2, hidden2, batch_first=True, bidirectional=True)
        self.norm2  = nn.LayerNorm(hidden2 * 2)
        self.drop2  = nn.Dropout(dropout)
        self.fc1    = nn.Linear(hidden2 * 4, 64)
        self.norm3  = nn.LayerNorm(64)
        self.act1   = nn.GELU()
        self.drop3  = nn.Dropout(dropout)
        self.fc2    = nn.Linear(64, 32)
        self.act2   = nn.GELU()
        self.out    = nn.Linear(32, num_classes)

    def forward(self, x):
        o, _ = self.lstm1(x)
        o    = self.drop1(self.norm1(o))
        o, _ = self.lstm2(o)
        o    = self.norm2(o)
        pooled = torch.cat([o[:, -1, :], o.mean(dim=1)], dim=1)
        pooled = self.drop2(pooled)
        h = self.drop3(self.act1(self.norm3(self.fc1(pooled))))
        h = self.act2(self.fc2(h))
        return self.out(h)


# ============================================================
# BUFFER PER TRACK
# ============================================================

class TrackBuffer:
    """
    Menyimpan riwayat fitur untuk satu track kendaraan.
    Setiap frame baru dimasukkan ke deque berukuran tetap (45 frame).
    Saat deque penuh, model bisa langsung diprediksi.
    """

    FEATURE_ORDER = [
        'offset_normalized',
        'velocity',
        'acceleration',
        'lane_width_px',
        'longitudinal_distance_m',
    ]

    def __init__(self, track_id, window_size=45):
        self.track_id    = track_id
        self.window_size = window_size
        self.buffer      = deque(maxlen=window_size)
        self.prev_dist   = None
        self.prev_time   = None
        self.prev_vel    = None
        self.last_result = None

        # Smoothing: simpan N prediksi terakhir, output majority vote
        self.pred_history = deque(maxlen=PREDICTION_SMOOTHING_FRAMES)  # [LSTM v2]

        # State untuk deteksi "lane change selesai" dan suppression
        self.raw_offset_history = deque(maxlen=LC_COMPLETED_WINDOW)  # raw offset per frame
        self.suppressed_frames  = 0    # counter: berapa frame lagi masih suppressed

    def update(self, offset_normalized, lane_width_px,
               longitudinal_distance_m, timestamp):
        """
        Masukkan satu frame baru ke buffer.

        Frame dilewati (tidak masuk buffer) jika:
        - lane_width_px < VALID_LANE_WIDTH_MIN (lajur tidak reliable)
        - |offset_normalized| > VALID_OFFSET_ABS_MAX (kemungkinan noise)
        - Salah satu nilai None

        Velocity dan acceleration dihitung dari frame sebelumnya,
        lalu semua fitur di-clip dan di-scale sebelum masuk buffer.
        """
        # Validasi input
        if offset_normalized is None or lane_width_px is None:
            return False
        if lane_width_px < VALID_LANE_WIDTH_MIN:
            return False
        if abs(offset_normalized) > VALID_OFFSET_ABS_MAX:
            return False

        # Hitung velocity (m/s)
        if self.prev_dist is not None and self.prev_time is not None:
            dt = timestamp - self.prev_time
            velocity = (longitudinal_distance_m - self.prev_dist) / dt if dt > 0 else 0.0
        else:
            velocity = 0.0

        # Smooth velocity
        if self.buffer:
            # buffer berisi nilai scaled, reverse-scale velocity untuk smooth
            # lebih simpel: smooth di raw space sebelum scale
            velocity = 0.7 * velocity + 0.3 * (self.prev_vel or 0.0)

        # Hitung acceleration (m/s^2)
        if self.prev_vel is not None and self.prev_time is not None:
            dt = timestamp - self.prev_time
            acceleration = (velocity - self.prev_vel) / dt if dt > 0 else 0.0
        else:
            acceleration = 0.0

        # Update state SEBELUM scaling
        self.prev_dist = longitudinal_distance_m
        self.prev_time = timestamp
        self.prev_vel  = velocity

        # Clip + scale semua fitur -- KUNCI PERBAIKAN
        scaled_features = scale_features(
            offset_normalized       = offset_normalized,
            velocity                = velocity,
            acceleration            = acceleration,
            lane_width_px           = lane_width_px,
            longitudinal_distance_m = longitudinal_distance_m,
        )

        # Simpan raw offset untuk deteksi LC selesai
        if offset_normalized is not None:
            self.raw_offset_history.append(float(offset_normalized))

        self.buffer.append(scaled_features)
        return True  # frame berhasil dimasukkan

    def is_ready(self):
        """True jika buffer sudah terisi penuh (45 frame)."""
        return len(self.buffer) >= self.window_size

    def get_sequence(self):
        """
        Kembalikan sequence sebagai numpy array shape (45, 5).
        Jika buffer < 45 frame, pad dengan repeat frame pertama di depan.
        Model dilatih dengan window 45 frame, jadi kita harus tetap kirim 45.
        """
        if not self.is_ready():
            return None
        buf_list = list(self.buffer)
        n = len(buf_list)
        if n >= 45:
            # Ambil 45 frame terakhir
            return np.array(buf_list[-45:], dtype=np.float32)
        else:
            # Pad dengan repeat frame pertama
            pad = [buf_list[0]] * (45 - n)
            return np.array(pad + buf_list, dtype=np.float32)


# ============================================================
# PREDICTOR UTAMA
# ============================================================

class LaneChangePredictor:
    """
    Wrapper model BI-LSTM yang mengelola buffer per track
    dan menjalankan inference.

    Cara integrasi ke simulasi.py:
        predictor = LaneChangePredictor()
        predictor.load()
        # di dalam process_frame, untuk setiap deteksi:
        result = predictor.update_and_predict(track_id, offset_normalized,
                     lane_width_px, longitudinal_distance_m, timestamp)
    """

    def __init__(self,
                 model_path=MODEL_PT_PATH,
                 config_path=MODEL_CONFIG_PATH,
                 confidence_threshold=CONFIDENCE_THRESHOLD,
                 lurus_threshold=LURUS_THRESHOLD):

        self.model_path           = model_path
        self.config_path          = config_path
        self.confidence_threshold = confidence_threshold
        self.lurus_threshold      = lurus_threshold

        self.model        = None
        self.device       = None
        self.track_buffers = {}   # dict: track_id -> TrackBuffer
        self.is_loaded    = False

    def load(self):
        """Load model dari disk. Panggil sekali saat inisialisasi."""
        # Pilih device
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        # Load config
        config_path = Path(self.config_path)
        if not config_path.exists():
            raise FileNotFoundError(
                f"Model config tidak ditemukan: {config_path}\n"
                f"Pastikan file model_config.json ada di folder outputs_v4b/model (di dalam folder PredictionRecommendation)."
            )

        with open(config_path) as f:
            cfg = json.load(f)

        # Bangun model
        self.model = BiLSTMv3(
            input_size   = cfg.get('input_size',   5),
            hidden1      = cfg.get('hidden1',      64),
            hidden2      = cfg.get('hidden2',      32),
            num_classes  = cfg.get('num_classes',  3),
            dropout      = cfg.get('dropout',      0.4),
        ).to(self.device)

        # Load bobot
        model_path = Path(self.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model weights tidak ditemukan: {model_path}"
            )

        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )
        self.model.eval()
        self.is_loaded = True

        print(f"[LaneChangePredictor] Model loaded: {model_path}")
        print(f"[LaneChangePredictor] Device: {self.device}")
        print(f"[LaneChangePredictor] Confidence threshold: {self.confidence_threshold}")
        print(f"[LaneChangePredictor] Lurus threshold: {self.lurus_threshold}")

    def _get_or_create_buffer(self, track_id):
        if track_id not in self.track_buffers:
            self.track_buffers[track_id] = TrackBuffer(track_id)
        return self.track_buffers[track_id]

    def update_and_predict(self, track_id, offset_normalized,
                           lane_width_px, longitudinal_distance_m,
                           timestamp):
        """
        Update buffer untuk track ini dan jalankan prediksi jika buffer penuh.

        Parameters
        ----------
        track_id                : int, ID track dari YOLO
        offset_normalized       : float, offset lateral dari tengah lajur
        lane_width_px           : float, lebar lajur dalam piksel
        longitudinal_distance_m : float, jarak longitudinal dalam meter
        timestamp               : float, waktu frame saat ini (detik)

        Returns
        -------
        dict atau None
            None jika buffer belum penuh (< 45 frame).
            dict jika prediksi tersedia:
            {
                'track_id'         : int,
                'predicted_class'  : int,      # 0, 1, atau 2
                'predicted_label'  : str,      # "Lurus", "Pindah Kiri", "Pindah Kanan"
                'confidence'       : float,    # probabilitas kelas yang diprediksi
                'probabilities'    : dict,     # prob semua kelas
                'is_uncertain'     : bool,     # True jika conf < threshold
                'frames_buffered'  : int,
            }
        """
        if not self.is_loaded:
            raise RuntimeError("Panggil predictor.load() terlebih dahulu")

        buf = self._get_or_create_buffer(track_id)

        # update() mengembalikan False jika frame tidak valid (noise, lane hilang, dsb)
        # Dalam kasus itu, kembalikan prediksi terakhir yang valid jika ada
        frame_accepted = buf.update(
            offset_normalized       = offset_normalized,
            lane_width_px           = lane_width_px,
            longitudinal_distance_m = float(longitudinal_distance_m),
            timestamp               = float(timestamp),
        )

        if not frame_accepted:
            return buf.last_result   # None jika belum pernah prediksi

        if not buf.is_ready():
            return None

        # --------------------------------------------------------
        # Deteksi "lane change selesai" -- suppress prediksi
        # Jika offset berubah drastis dalam window pendek,
        # kendaraan sudah pindah lajur -> reset buffer dan tahan prediksi
        # --------------------------------------------------------
        if len(buf.raw_offset_history) >= LC_COMPLETED_WINDOW:
            offsets = list(buf.raw_offset_history)
            total_delta = abs(offsets[-1] - offsets[0])
            if total_delta >= LC_COMPLETED_OFFSET_DELTA:
                # LC selesai terdeteksi: reset buffer dan mulai suppression
                buf.buffer.clear()
                buf.pred_history.clear()
                buf.raw_offset_history.clear()
                buf.prev_dist = None
                buf.prev_time = None
                buf.prev_vel  = None
                buf.suppressed_frames = LC_SUPPRESSION_FRAMES
                buf.last_result = None
                return None   # sembunyikan prediksi

        # Countdown suppression
        if buf.suppressed_frames > 0:
            buf.suppressed_frames -= 1
            return None   # masih dalam periode suppression

        result = self._predict(buf.get_sequence(), track_id)
        buf.last_result = result
        return result

    def _predict(self, sequence_np, track_id):
        """Jalankan satu forward pass untuk sequence (45, 5), dengan smoothing."""
        x = torch.tensor(sequence_np, dtype=torch.float32)
        x = x.unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(x)
            probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        # [LSTM v2] Threshold per kelas -- mengatasi bias "Pindah Kiri"
        # Formula: argmax(prob / threshold)
        # Threshold tinggi = butuh prob lebih besar untuk menang
        thresholds = np.array([LURUS_THRESHOLD, KIRI_THRESHOLD, KANAN_THRESHOLD])
        scaled     = probs / thresholds
        raw_class  = int(scaled.argmax())

        # [LSTM v2] Smoothing: tambahkan prediksi ke history, output majority vote
        buf = self.track_buffers[track_id]
        buf.pred_history.append(raw_class)

        # Majority vote dari N frame terakhir
        if len(buf.pred_history) >= PREDICTION_SMOOTHING_FRAMES:
            counts      = np.bincount(list(buf.pred_history), minlength=3)
            pred_class  = int(counts.argmax())
        else:
            pred_class  = raw_class   # belum cukup history, pakai raw

        return {
            'track_id'        : track_id,
            'predicted_class' : pred_class,
            'predicted_label' : LABEL_MAP[pred_class],
            'confidence'      : round(float(probs[pred_class]), 4),
            'probabilities'   : {
                LABEL_MAP[i]: round(float(p), 4)
                for i, p in enumerate(probs)
            },
            'is_uncertain'    : float(probs[pred_class]) < self.confidence_threshold,
            'frames_buffered' : len(buf.buffer),
        }

    def remove_track(self, track_id):
        """Hapus buffer track yang sudah tidak terdeteksi."""
        self.track_buffers.pop(track_id, None)

    def cleanup_stale_tracks(self, active_track_ids):
        """
        Hapus buffer untuk track yang tidak lagi aktif.
        Panggil sekali per frame dengan set track_id yang aktif.
        """
        stale = set(self.track_buffers.keys()) - set(active_track_ids)
        for tid in stale:
            self.remove_track(tid)

    @property
    def n_active_tracks(self):
        return len(self.track_buffers)
