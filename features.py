"""
AUTHENTIC.ME - Feature extraction module
==========================================

Estrae feature dinamiche dal viso che costituiscono la "firma comportamentale"
di una persona. Queste feature catturano COME una persona si muove, non
COME APPARE, ed e' molto piu' difficile da falsificare con un deepfake.

Feature estratte per frame:
  - EAR (Eye Aspect Ratio) sinistro e destro -> rileva i blink
  - MAR (Mouth Aspect Ratio) -> dinamica del parlato
  - Head pose (pitch, yaw, roll) -> oscillazione testa
  - Iris position normalizzata -> direzione sguardo (saccadi)

Feature aggregate (firma):
  - Statistiche blink (rate, durata, asimmetria L/R)
  - Statistiche head pose (varianza, autocorrelazione)
  - Saccade rate e gaze entropy
  - FFT spettrale dei landmark principali (ognuno ha frequenze caratteristiche)
  - Cross-correlation tra movimenti (es. testa-sguardo)
"""

from __future__ import annotations

import numpy as np
import cv2
import mediapipe as mp
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple
import json


# -----------------------------------------------------------------------------
# Costanti: indici landmark MediaPipe Face Mesh (478 punti totali, refined model)
# Riferimento ufficiale:
# https://github.com/google/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png
# -----------------------------------------------------------------------------

# Per EAR (Eye Aspect Ratio): 6 punti per occhio in ordine [out, top1, top2, in, bot2, bot1]
LEFT_EYE_EAR  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380]

# Per MAR (Mouth Aspect Ratio)
MOUTH_OUTER = [78, 81, 13, 311, 308, 402, 14, 178]

# Per head pose (solvePnP)
# Usiamo i 6 punti canonici 3D->2D: naso, mento, occhio sx esterno, dx esterno, bocca sx, bocca dx
HEAD_POSE_2D_INDICES = [1, 152, 263, 33, 287, 57]
HEAD_POSE_3D_MODEL = np.array([
    [   0.0,    0.0,    0.0 ],   # naso (tip)
    [   0.0, -330.0,  -65.0 ],   # mento
    [-225.0,  170.0, -135.0 ],   # occhio dx esterno
    [ 225.0,  170.0, -135.0 ],   # occhio sx esterno
    [-150.0, -150.0, -125.0 ],   # bocca dx
    [ 150.0, -150.0, -125.0 ],   # bocca sx
], dtype=np.float32)

# Iris (solo con refine_landmarks=True)
LEFT_IRIS_CENTER  = 468
RIGHT_IRIS_CENTER = 473
LEFT_EYE_CORNERS  = (33, 133)   # outer, inner
RIGHT_EYE_CORNERS = (362, 263)


# -----------------------------------------------------------------------------
# Tipi
# -----------------------------------------------------------------------------

@dataclass
class FrameFeatures:
    """Feature estratte da un singolo frame video."""
    timestamp: float
    left_ear: float
    right_ear: float
    mar: float
    pitch: float
    yaw: float
    roll: float
    iris_x_norm: float   # posizione iride normalizzata [-1, 1] orizzontale
    iris_y_norm: float   # posizione iride normalizzata [-1, 1] verticale
    face_present: bool


# -----------------------------------------------------------------------------
# Helpers geometrici
# -----------------------------------------------------------------------------

def _xy(landmarks, i: int) -> np.ndarray:
    return np.array([landmarks[i].x, landmarks[i].y], dtype=np.float32)


def eye_aspect_ratio(landmarks, indices: List[int]) -> float:
    """EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    Valori tipici: ~0.30 occhio aperto, <0.20 occhio chiuso (blink)."""
    p = [_xy(landmarks, i) for i in indices]
    v1 = np.linalg.norm(p[1] - p[5])
    v2 = np.linalg.norm(p[2] - p[4])
    h  = np.linalg.norm(p[0] - p[3])
    return float((v1 + v2) / (2.0 * h + 1e-9))


def mouth_aspect_ratio(landmarks) -> float:
    """MAR analogo all'EAR ma per la bocca: alto = bocca aperta."""
    p = [_xy(landmarks, i) for i in MOUTH_OUTER]
    v1 = np.linalg.norm(p[1] - p[7])
    v2 = np.linalg.norm(p[2] - p[6])
    v3 = np.linalg.norm(p[3] - p[5])
    h  = np.linalg.norm(p[0] - p[4])
    return float((v1 + v2 + v3) / (3.0 * h + 1e-9))


def head_pose(landmarks, image_w: int, image_h: int) -> Tuple[float, float, float]:
    """Ritorna (pitch, yaw, roll) in gradi usando solvePnP."""
    pts_2d = np.array([
        [landmarks[i].x * image_w, landmarks[i].y * image_h]
        for i in HEAD_POSE_2D_INDICES
    ], dtype=np.float32)

    focal = image_w
    cam_matrix = np.array([
        [focal, 0,     image_w / 2.0],
        [0,     focal, image_h / 2.0],
        [0,     0,     1            ],
    ], dtype=np.float32)
    dist = np.zeros((4, 1), dtype=np.float32)

    ok, rvec, _ = cv2.solvePnP(HEAD_POSE_3D_MODEL, pts_2d, cam_matrix, dist,
                                flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    # Eulero ZYX
    sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
    if sy > 1e-6:
        pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
        yaw   = np.degrees(np.arctan2( rmat[1, 0], rmat[0, 0]))
        roll  = np.degrees(np.arctan2( rmat[2, 1], rmat[2, 2]))
    else:
        pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
        yaw   = 0.0
        roll  = np.degrees(np.arctan2(-rmat[1, 2], rmat[1, 1]))
    return float(pitch), float(yaw), float(roll)


def iris_position(landmarks, eye_corners: Tuple[int, int], iris_idx: int
                  ) -> Tuple[float, float]:
    """Posizione iride normalizzata rispetto agli angoli dell'occhio.
    -1 = tutto verso l'angolo esterno, +1 = tutto verso l'angolo interno (asse x).
    L'asse y e' relativo all'apertura verticale dell'occhio."""
    outer = _xy(landmarks, eye_corners[0])
    inner = _xy(landmarks, eye_corners[1])
    iris  = _xy(landmarks, iris_idx)
    eye_w = inner - outer
    eye_w_norm = eye_w / (np.linalg.norm(eye_w) + 1e-9)
    rel = iris - (outer + inner) / 2.0
    x_proj = float(np.dot(rel, eye_w_norm) / (np.linalg.norm(eye_w) / 2.0 + 1e-9))
    # asse perpendicolare per y
    perp = np.array([-eye_w_norm[1], eye_w_norm[0]])
    y_proj = float(np.dot(rel, perp) / (np.linalg.norm(eye_w) / 4.0 + 1e-9))
    return x_proj, y_proj


# -----------------------------------------------------------------------------
# Estrattore principale
# -----------------------------------------------------------------------------

class FaceFeatureExtractor:
    """Wrapper di MediaPipe Face Mesh con estrazione feature per frame."""

    def __init__(self, max_num_faces: int = 1, min_detection_confidence: float = 0.5):
        self.mp_face = mp.solutions.face_mesh
        self.face_mesh = self.mp_face.FaceMesh(
            max_num_faces=max_num_faces,
            refine_landmarks=True,   # necessario per iris
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )

    def process_frame(self, frame_bgr: np.ndarray, timestamp: float
                      ) -> FrameFeatures:
        """Processa un frame BGR e ritorna feature. Se nessun volto: face_present=False."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self.face_mesh.process(rgb)

        if not result.multi_face_landmarks:
            return FrameFeatures(timestamp, 0, 0, 0, 0, 0, 0, 0, 0, False)

        lms = result.multi_face_landmarks[0].landmark
        left_ear  = eye_aspect_ratio(lms, LEFT_EYE_EAR)
        right_ear = eye_aspect_ratio(lms, RIGHT_EYE_EAR)
        mar       = mouth_aspect_ratio(lms)
        pitch, yaw, roll = head_pose(lms, w, h)
        lix, liy = iris_position(lms, LEFT_EYE_CORNERS, LEFT_IRIS_CENTER)
        rix, riy = iris_position(lms, RIGHT_EYE_CORNERS, RIGHT_IRIS_CENTER)
        ix = (lix + rix) / 2.0
        iy = (liy + riy) / 2.0

        return FrameFeatures(
            timestamp=timestamp,
            left_ear=left_ear, right_ear=right_ear, mar=mar,
            pitch=pitch, yaw=yaw, roll=roll,
            iris_x_norm=ix, iris_y_norm=iy,
            face_present=True,
        )

    def close(self):
        self.face_mesh.close()


# -----------------------------------------------------------------------------
# Aggregazione: sequenza di frame -> firma comportamentale
# -----------------------------------------------------------------------------

# Soglia EAR per dichiarare un blink (calibrazione tipica MediaPipe)
EAR_BLINK_THRESHOLD = 0.21
# Numero minimo di frame consecutivi sotto-soglia per contare un blink (anti-rumore)
EAR_BLINK_MIN_FRAMES = 2


def detect_blinks(ear_series: np.ndarray, timestamps: np.ndarray
                  ) -> List[Tuple[float, float]]:
    """Ritorna lista di (start_t, duration_sec) per ogni blink rilevato."""
    blinks = []
    closed = False
    start_idx = 0
    for i, ear in enumerate(ear_series):
        if not closed and ear < EAR_BLINK_THRESHOLD:
            closed = True
            start_idx = i
        elif closed and ear >= EAR_BLINK_THRESHOLD:
            closed = False
            length = i - start_idx
            if length >= EAR_BLINK_MIN_FRAMES:
                blinks.append((float(timestamps[start_idx]),
                               float(timestamps[i] - timestamps[start_idx])))
    return blinks


def spectral_signature(series: np.ndarray, fs: float, n_bins: int = 8
                       ) -> np.ndarray:
    """Calcola la firma spettrale (energia in n_bins bande di frequenza).
    Funziona come 'voiceprint' ma per il movimento facciale."""
    if len(series) < 8:
        return np.zeros(n_bins)
    s = series - np.mean(series)
    fft = np.abs(np.fft.rfft(s))
    freqs = np.fft.rfftfreq(len(s), d=1.0 / fs)
    # bande logaritmiche da 0.1 a 8 Hz (range espressivita' facciale umana)
    bands = np.logspace(np.log10(0.1), np.log10(8.0), n_bins + 1)
    energies = np.zeros(n_bins)
    for k in range(n_bins):
        mask = (freqs >= bands[k]) & (freqs < bands[k + 1])
        if np.any(mask):
            energies[k] = float(np.sum(fft[mask] ** 2))
    # normalizzazione (la firma e' relativa, non assoluta)
    total = np.sum(energies)
    if total > 0:
        energies = energies / total
    return energies


def aggregate_signature(frames: List[FrameFeatures], fs: float = 30.0) -> dict:
    """Converte una lista di FrameFeatures in una firma comportamentale aggregata.
    La firma e' un dict di scalari + vettori, JSON-friendly."""
    valid = [f for f in frames if f.face_present]
    if len(valid) < 30:
        raise ValueError(f"Non abbastanza frame validi: {len(valid)} (servono >=30)")

    ts        = np.array([f.timestamp     for f in valid])
    left_ear  = np.array([f.left_ear      for f in valid])
    right_ear = np.array([f.right_ear     for f in valid])
    mar       = np.array([f.mar           for f in valid])
    pitch     = np.array([f.pitch         for f in valid])
    yaw       = np.array([f.yaw           for f in valid])
    roll      = np.array([f.roll          for f in valid])
    ix        = np.array([f.iris_x_norm   for f in valid])
    iy        = np.array([f.iris_y_norm   for f in valid])

    duration_sec = float(ts[-1] - ts[0])
    mean_ear = (left_ear + right_ear) / 2.0

    # === Blink statistics ===
    blinks_L = detect_blinks(left_ear, ts)
    blinks_R = detect_blinks(right_ear, ts)
    blinks_M = detect_blinks(mean_ear, ts)

    blink_rate_per_min = len(blinks_M) / max(duration_sec / 60.0, 1e-3)
    blink_durations = [d for _, d in blinks_M]
    blink_dur_mean = float(np.mean(blink_durations)) if blink_durations else 0.0
    blink_dur_std  = float(np.std (blink_durations)) if blink_durations else 0.0
    # asimmetria temporale L/R: ognuno ha la sua
    blink_LR_asym  = float(abs(len(blinks_L) - len(blinks_R)) /
                            max(len(blinks_L) + len(blinks_R), 1))

    # variabilita' intervalli tra blink (IBI)
    if len(blinks_M) >= 2:
        starts = np.array([b[0] for b in blinks_M])
        ibi = np.diff(starts)
        ibi_mean = float(np.mean(ibi))
        ibi_std  = float(np.std (ibi))
    else:
        ibi_mean = ibi_std = 0.0

    # === Head pose dynamics ===
    pose_stats = {
        "pitch_std": float(np.std(pitch)),
        "yaw_std":   float(np.std(yaw)),
        "roll_std":  float(np.std(roll)),
        "pitch_range": float(np.ptp(pitch)),
        "yaw_range":   float(np.ptp(yaw)),
        "roll_range":  float(np.ptp(roll)),
    }

    # === Gaze / saccadi ===
    # Una saccade = grande variazione brusca della posizione iride
    iris_speed = np.sqrt(np.diff(ix) ** 2 + np.diff(iy) ** 2) * fs
    saccade_thresh = float(np.quantile(iris_speed, 0.9)) if len(iris_speed) else 0.0
    saccades = np.sum(iris_speed > max(saccade_thresh, 0.5))
    saccade_rate = float(saccades / max(duration_sec, 1e-3))
    # gaze entropy: distribuzione delle direzioni di sguardo
    hist, _, _ = np.histogram2d(ix, iy, bins=8, range=[[-1.5, 1.5], [-1.5, 1.5]])
    p = hist / max(hist.sum(), 1)
    p_nonzero = p[p > 0]
    gaze_entropy = float(-np.sum(p_nonzero * np.log2(p_nonzero)))

    # === Spectral signatures (firma 'sonora' del movimento) ===
    spec_ear   = spectral_signature(mean_ear, fs).tolist()
    spec_pitch = spectral_signature(pitch,    fs).tolist()
    spec_yaw   = spectral_signature(yaw,      fs).tolist()
    spec_mar   = spectral_signature(mar,      fs).tolist()

    # === Cross-correlazione head-gaze (vestibulo-oculare personale) ===
    # quando giri la testa, gli occhi compensano con un ritardo che e' personale
    if len(yaw) > 10:
        yaw_d  = np.diff(yaw)
        ix_d   = np.diff(ix)
        cc = np.corrcoef(yaw_d, ix_d)[0, 1]
        head_eye_corr = float(0.0 if np.isnan(cc) else cc)
    else:
        head_eye_corr = 0.0

    signature = {
        "version": "0.1.0",
        "duration_sec": duration_sec,
        "n_frames_valid": len(valid),
        "n_frames_total": len(frames),
        "fps_effective": float(len(valid) / max(duration_sec, 1e-3)),

        "blink": {
            "rate_per_min": float(blink_rate_per_min),
            "duration_mean_sec": blink_dur_mean,
            "duration_std_sec": blink_dur_std,
            "lr_asymmetry": blink_LR_asym,
            "interval_mean_sec": ibi_mean,
            "interval_std_sec": ibi_std,
        },

        "head_pose": pose_stats,

        "gaze": {
            "saccade_rate_per_sec": saccade_rate,
            "gaze_entropy_bits": gaze_entropy,
            "head_eye_correlation": head_eye_corr,
        },

        "spectral": {
            "ear":   spec_ear,
            "pitch": spec_pitch,
            "yaw":   spec_yaw,
            "mar":   spec_mar,
        },
    }
    return signature


# -----------------------------------------------------------------------------
# Serializzazione: vettore numerico per confronto Mahalanobis
# -----------------------------------------------------------------------------

def signature_to_vector(sig: dict) -> np.ndarray:
    """Linearizza la signature in un vettore numerico fisso, ordinato.
    Cosi' possiamo calcolare distanze tra firme."""
    v = []
    b = sig["blink"]
    v += [b["rate_per_min"], b["duration_mean_sec"], b["duration_std_sec"],
          b["lr_asymmetry"], b["interval_mean_sec"], b["interval_std_sec"]]
    h = sig["head_pose"]
    v += [h["pitch_std"], h["yaw_std"], h["roll_std"],
          h["pitch_range"], h["yaw_range"], h["roll_range"]]
    g = sig["gaze"]
    v += [g["saccade_rate_per_sec"], g["gaze_entropy_bits"], g["head_eye_correlation"]]
    s = sig["spectral"]
    v += s["ear"] + s["pitch"] + s["yaw"] + s["mar"]
    return np.array(v, dtype=np.float64)


FEATURE_NAMES = (
    ["blink/rate_per_min", "blink/dur_mean", "blink/dur_std",
     "blink/lr_asym", "blink/ibi_mean", "blink/ibi_std"] +
    ["head/pitch_std", "head/yaw_std", "head/roll_std",
     "head/pitch_range", "head/yaw_range", "head/roll_range"] +
    ["gaze/saccade_rate", "gaze/entropy", "gaze/head_eye_corr"] +
    [f"spec_ear/b{i}"   for i in range(8)] +
    [f"spec_pitch/b{i}" for i in range(8)] +
    [f"spec_yaw/b{i}"   for i in range(8)] +
    [f"spec_mar/b{i}"   for i in range(8)]
)


def save_signature(sig: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sig, f, indent=2)


def load_signature(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
