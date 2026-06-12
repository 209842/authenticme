"""
AUTHENTIC.ME - Verification
============================

Confronta un nuovo segmento (webcam live o file video) contro una signature
registrata. Ritorna uno score di autenticita' [0, 100].

Uso:
    python verify.py --against signatures/enrico.signature.json
    python verify.py --against signatures/enrico.signature.json --video test.mp4
    python verify.py --against signatures/enrico.signature.json --duration 30

Come funziona lo score:
  1. Estrae le stesse feature usate in enroll.
  2. Calcola distanza pesata feature-by-feature.
  3. Mappa la distanza su una probabilita' di autenticita' tramite
     una sigmoide calibrata (soglia a distanza == sigma).

NOTE: per uno score statisticamente solido servirebbe un set di "enrollment
multipli" per stimare la varianza intra-persona. In assenza di quello, usiamo
prior basati su valori tipici della popolazione, che e' un compromesso ma
gia' funzionale come prototipo.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from features import (
    FaceFeatureExtractor,
    aggregate_signature,
    load_signature,
    signature_to_vector,
    FEATURE_NAMES,
)


# Sigma di riferimento per ogni feature (varianza intra-persona attesa).
# Stimate empiricamente da letteratura su behavioral biometrics.
# Le feature spettrali sono gia' normalizzate (somma=1) quindi sigma ~ 0.1.
SIGMA_REF = np.array([
    # blink:
    4.0,   # rate_per_min
    0.04,  # dur_mean
    0.03,  # dur_std
    0.15,  # lr_asym
    1.5,   # ibi_mean
    1.2,   # ibi_std
    # head_pose:
    3.0, 3.0, 3.0,            # pitch/yaw/roll std
    8.0, 10.0, 6.0,           # pitch/yaw/roll range
    # gaze:
    0.5, 0.8, 0.3,
    # spectral (4 bande x 8 = 32 valori), tutti ~0.08
    *([0.08] * 32),
], dtype=np.float64)


def weighted_mahalanobis(v_a: np.ndarray, v_b: np.ndarray,
                          sigma: np.ndarray) -> float:
    """Distanza tipo-Mahalanobis con covarianza diagonale (= sigma^2)."""
    diff = v_a - v_b
    z2 = (diff / sigma) ** 2
    return float(np.sqrt(np.sum(z2)))


def distance_to_score(d: float, dim: int) -> float:
    """Mappa una distanza in uno score 0-100.
    Per d == sqrt(dim) (= ogni feature off di 1 sigma in media) -> ~50.
    Per d == 0 -> ~100.  Per d >> sqrt(dim) -> ~0."""
    threshold = np.sqrt(dim)
    # sigmoide centrata in threshold, con slope inverso a sqrt(dim)
    slope = max(0.5, threshold / 4.0)
    x = (threshold - d) / slope
    score = 100.0 / (1.0 + np.exp(-x))
    return float(score)


def per_feature_z(v_a: np.ndarray, v_b: np.ndarray, sigma: np.ndarray):
    """Ritorna z-score per ogni feature, utile per spiegabilita'."""
    return (v_a - v_b) / sigma


def parse_args():
    p = argparse.ArgumentParser(description="Verify against an enrolled signature.")
    p.add_argument("--against", required=True,
                   help="Path al file signature JSON di riferimento")
    p.add_argument("--video", default=None,
                   help="Path a un file video da verificare (mp4, mov, ...)")
    p.add_argument("--camera", type=int, default=0,
                   help="Indice webcam (se non specifichi --video)")
    p.add_argument("--duration", type=float, default=30.0,
                   help="Durata recording webcam in secondi (default 30)")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--explain", action="store_true",
                   help="Mostra il breakdown per feature")
    return p.parse_args()


def capture_from_webcam(camera_idx: int, duration: float,
                         no_preview: bool, extractor: FaceFeatureExtractor):
    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"ERRORE: webcam {camera_idx} non disponibile", file=sys.stderr)
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print(f"[VERIFY] Recording {duration:.0f}s dalla webcam...")
    frames = []
    start = time.time()
    try:
        while True:
            elapsed = time.time() - start
            if elapsed >= duration:
                break
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            feat = extractor.process_frame(frame, timestamp=elapsed)
            frames.append(feat)
            if not no_preview:
                color = (0, 220, 120) if feat.face_present else (0, 80, 220)
                cv2.putText(frame, f"VERIFY {int(elapsed)}s/{int(duration)}s",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.imshow("AUTHENTIC.ME - Verify", frame)
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return frames


def capture_from_video(video_path: str, extractor: FaceFeatureExtractor):
    print(f"[VERIFY] Lettura video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERRORE: impossibile aprire video {video_path}", file=sys.stderr)
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"        fps={fps:.1f}, frames totali={n_total}")

    frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts = idx / fps
        feat = extractor.process_frame(frame, timestamp=ts)
        frames.append(feat)
        idx += 1
        if idx % 60 == 0:
            print(f"        ...{idx}/{n_total} frame processati")
    cap.release()
    return frames


def main():
    args = parse_args()

    sig_path = Path(args.against)
    if not sig_path.exists():
        print(f"ERRORE: signature non trovata: {sig_path}", file=sys.stderr)
        sys.exit(1)

    print(f"[VERIFY] Carico signature di riferimento: {sig_path}")
    ref_sig = load_signature(str(sig_path))
    v_ref = signature_to_vector(ref_sig)

    extractor = FaceFeatureExtractor()

    if args.video:
        frames = capture_from_video(args.video, extractor)
    else:
        frames = capture_from_webcam(args.camera, args.duration,
                                       args.no_preview, extractor)

    extractor.close()

    print(f"\n[VERIFY] Aggregazione di {len(frames)} frame...")
    try:
        test_sig = aggregate_signature(frames, fs=30.0)
    except ValueError as e:
        print(f"ERRORE: {e}", file=sys.stderr)
        sys.exit(2)
    v_test = signature_to_vector(test_sig)

    # Confronto
    d = weighted_mahalanobis(v_ref, v_test, SIGMA_REF)
    score = distance_to_score(d, dim=len(v_ref))

    verdict = ("MATCH"     if score >= 70 else
               "SOSPETTO"  if score >= 40 else
               "MISMATCH")
    color = ("\033[92m" if verdict == "MATCH" else
             "\033[93m" if verdict == "SOSPETTO" else
             "\033[91m")
    reset = "\033[0m"

    print("\n" + "=" * 64)
    print(f"  VERIFICA COMPLETATA")
    print("=" * 64)
    print(f"  Distanza        : {d:.2f}  (threshold ~{np.sqrt(len(v_ref)):.2f})")
    print(f"  Score autenticita': {score:6.1f} / 100")
    print(f"  Verdetto        : {color}{verdict}{reset}")
    print()

    if args.explain:
        z = per_feature_z(v_ref, v_test, SIGMA_REF)
        # ordina per |z| decrescente, mostra top 10
        order = np.argsort(-np.abs(z))
        print("  Top contributi (feature, z-score, ref, test):")
        print("  " + "-" * 60)
        for i in order[:12]:
            print(f"  {FEATURE_NAMES[i]:25s}  z={z[i]:+5.2f}   "
                  f"ref={v_ref[i]:8.3f}   test={v_test[i]:8.3f}")

    # exit code != 0 se mismatch (utile per script / CI)
    if verdict == "MATCH":
        sys.exit(0)
    elif verdict == "SOSPETTO":
        sys.exit(3)
    else:
        sys.exit(4)


if __name__ == "__main__":
    main()
