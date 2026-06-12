"""
AUTHENTIC.ME - Enrollment
==========================

Registra 2 minuti (default) di te che parli alla webcam e crea la tua
"firma comportamentale". Salva un file JSON con la firma aggregata e un
file NPZ con tutti i frame grezzi (utili per fine-tuning futuro).

Uso:
    python enroll.py --name enrico
    python enroll.py --name enrico --duration 120 --camera 0

Suggerimenti per un buon enrollment:
  - Buona luce frontale, niente controluce
  - Parla NATURALMENTE per 2 minuti (racconta la tua giornata)
  - Guarda lo schermo, ma muovi la testa come fai normalmente
  - Non fissare il vuoto: deve essere comportamento autentico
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
    save_signature,
    signature_to_vector,
    FEATURE_NAMES,
)


def parse_args():
    p = argparse.ArgumentParser(description="Enroll a behavioral face signature.")
    p.add_argument("--name", required=True, help="Nome identita' (es. 'enrico')")
    p.add_argument("--duration", type=float, default=120.0,
                   help="Durata enrollment in secondi (default 120)")
    p.add_argument("--camera", type=int, default=0, help="Indice webcam (default 0)")
    p.add_argument("--out-dir", default="signatures", help="Cartella output")
    p.add_argument("--no-preview", action="store_true",
                   help="Disabilita la finestra di preview")
    return p.parse_args()


def draw_hud(frame, elapsed, total, face_present, ear, blinks_so_far):
    """Overlay UI sul preview."""
    h, w = frame.shape[:2]
    # Barra di progresso
    pct = min(elapsed / total, 1.0)
    bar_w = int((w - 40) * pct)
    cv2.rectangle(frame, (20, h - 60), (w - 20, h - 30), (50, 50, 50), -1)
    color = (0, 220, 120) if face_present else (0, 80, 220)
    cv2.rectangle(frame, (20, h - 60), (20 + bar_w, h - 30), color, -1)
    cv2.putText(frame, f"{int(elapsed):3d}s / {int(total):d}s",
                (24, h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    status = "FACE OK" if face_present else "NO FACE"
    cv2.putText(frame, status, (24, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 220, 120) if face_present else (0, 80, 220), 2)
    cv2.putText(frame, f"EAR: {ear:.2f}   Blinks: {blinks_so_far}", (24, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(frame, "Parla naturalmente. Premi Q per annullare.", (24, h - 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[AUTHENTIC.ME] Apertura webcam {args.camera}...")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"ERRORE: impossibile aprire webcam {args.camera}", file=sys.stderr)
        sys.exit(1)

    # Tenta full HD se possibile
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print(f"[AUTHENTIC.ME] Inizializzazione modello facciale...")
    extractor = FaceFeatureExtractor()

    print(f"[AUTHENTIC.ME] Registrazione di {args.duration:.0f}s per '{args.name}'")
    print("              Parla naturalmente. Pronto in 3 secondi...")

    # Countdown
    for n in (3, 2, 1):
        ok, frame = cap.read()
        if ok:
            cv2.putText(frame, f"{n}", (frame.shape[1] // 2 - 30, frame.shape[0] // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 4.0, (0, 255, 255), 6)
            if not args.no_preview:
                cv2.imshow("AUTHENTIC.ME - Enroll", frame)
                cv2.waitKey(1)
        time.sleep(1.0)

    print("[AUTHENTIC.ME] >>> REGISTRAZIONE IN CORSO <<<")

    frames_features = []
    start_t = time.time()
    last_print = start_t
    blinks_so_far = 0
    last_ear_above = True

    try:
        while True:
            elapsed = time.time() - start_t
            if elapsed >= args.duration:
                break

            ok, frame = cap.read()
            if not ok:
                print("[!] Frame drop", file=sys.stderr)
                continue

            # Specchio (piu' naturale per l'utente)
            frame = cv2.flip(frame, 1)

            feat = extractor.process_frame(frame, timestamp=elapsed)
            frames_features.append(feat)

            # Blink counter live (solo per HUD)
            mean_ear = (feat.left_ear + feat.right_ear) / 2.0 if feat.face_present else 0.3
            if last_ear_above and mean_ear < 0.21:
                last_ear_above = False
            elif not last_ear_above and mean_ear >= 0.21:
                last_ear_above = True
                blinks_so_far += 1

            if not args.no_preview:
                draw_hud(frame, elapsed, args.duration, feat.face_present,
                         mean_ear, blinks_so_far)
                cv2.imshow("AUTHENTIC.ME - Enroll", frame)
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    print("[AUTHENTIC.ME] Annullato dall'utente.")
                    return

            # Log progress su stdout
            if time.time() - last_print > 5.0:
                valid = sum(1 for f in frames_features if f.face_present)
                pct_valid = 100.0 * valid / max(len(frames_features), 1)
                print(f"  {elapsed:5.1f}s | frames: {len(frames_features):4d}"
                      f" | con volto: {pct_valid:5.1f}% | blink: {blinks_so_far}")
                last_print = time.time()

    finally:
        cap.release()
        cv2.destroyAllWindows()
        extractor.close()

    # Aggregazione
    print(f"\n[AUTHENTIC.ME] Aggregazione di {len(frames_features)} frame in signature...")
    try:
        signature = aggregate_signature(frames_features, fs=30.0)
    except ValueError as e:
        print(f"ERRORE: {e}", file=sys.stderr)
        sys.exit(2)

    # Salva
    json_path = out_dir / f"{args.name}.signature.json"
    save_signature(signature, str(json_path))

    # Salva anche i raw per debug / re-aggregation
    raw_path = out_dir / f"{args.name}.raw.npz"
    np.savez_compressed(
        str(raw_path),
        timestamp = np.array([f.timestamp     for f in frames_features]),
        left_ear  = np.array([f.left_ear      for f in frames_features]),
        right_ear = np.array([f.right_ear     for f in frames_features]),
        mar       = np.array([f.mar           for f in frames_features]),
        pitch     = np.array([f.pitch         for f in frames_features]),
        yaw       = np.array([f.yaw           for f in frames_features]),
        roll      = np.array([f.roll          for f in frames_features]),
        iris_x    = np.array([f.iris_x_norm   for f in frames_features]),
        iris_y    = np.array([f.iris_y_norm   for f in frames_features]),
        face_present = np.array([f.face_present for f in frames_features]),
    )

    # Report
    print("\n" + "=" * 64)
    print(f"  ENROLLMENT COMPLETATO: {args.name}")
    print("=" * 64)
    print(f"  Durata effettiva : {signature['duration_sec']:.1f}s")
    print(f"  Frame con volto  : {signature['n_frames_valid']}/{signature['n_frames_total']}")
    print(f"  FPS effettivi    : {signature['fps_effective']:.1f}")
    print(f"  Blink rate       : {signature['blink']['rate_per_min']:.1f}/min")
    print(f"  Blink dur. media : {signature['blink']['duration_mean_sec']*1000:.0f}ms")
    print(f"  Yaw range        : {signature['head_pose']['yaw_range']:.1f} gradi")
    print(f"  Saccade rate     : {signature['gaze']['saccade_rate_per_sec']:.2f}/s")
    print(f"  Gaze entropy     : {signature['gaze']['gaze_entropy_bits']:.2f} bit")
    print()
    print(f"  Signature -> {json_path}")
    print(f"  Raw data  -> {raw_path}")
    print()
    print("  Prossimo step: python verify.py --against", json_path.name)


if __name__ == "__main__":
    main()
