"""
AUTHENTIC.ME - GUI
==================

Interfaccia grafica per il prototipo behavioral anti-deepfake.
Costruita con CustomTkinter (look moderno, cross-platform).

Avvio:
    python app.py

Architettura:
    - Sidebar a sinistra: navigazione tra Home / Signatures / About
    - Area centrale: cambia in base alla schermata
    - Webcam preview embedded usando PIL (no finestra OpenCV separata)
    - Threading per non bloccare la UI durante le registrazioni
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Optional

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk

# Codice locale
from features import (
    FaceFeatureExtractor,
    aggregate_signature,
    load_signature,
    save_signature,
    signature_to_vector,
    FEATURE_NAMES,
)
from verify import (
    SIGMA_REF,
    weighted_mahalanobis,
    distance_to_score,
    per_feature_z,
)


# -----------------------------------------------------------------------------
# Costanti UI
# -----------------------------------------------------------------------------

APP_NAME       = "AUTHENTIC.ME"
APP_TAGLINE    = "Behavioral Anti-Deepfake"
SIGNATURES_DIR = Path("signatures")
SIGNATURES_DIR.mkdir(exist_ok=True)

# Colori (overlay sopra il tema customtkinter)
COLOR_PRIMARY    = "#1e88e5"   # blu
COLOR_SUCCESS    = "#43a047"   # verde
COLOR_WARNING    = "#fb8c00"   # arancione
COLOR_DANGER     = "#e53935"   # rosso
COLOR_PURPLE     = "#8e24aa"
COLOR_DIM        = "#9e9e9e"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


# -----------------------------------------------------------------------------
# Worker: estrazione feature da webcam o video, eseguito in thread separato
# -----------------------------------------------------------------------------

class CaptureWorker(threading.Thread):
    """Thread che apre la webcam (o un file video), legge frame, estrae feature.
    Comunica con la UI tramite callback (chiamate via root.after())."""

    def __init__(
        self,
        source,                          # int camera index o str path video
        duration: float,                 # secondi (per webcam) - ignorato per video file
        on_frame,                        # callback(BGR frame, FrameFeatures)
        on_progress,                     # callback(elapsed_sec, total_sec)
        on_done,                         # callback(frames_list)
        on_error,                        # callback(error_message)
    ):
        super().__init__(daemon=True)
        self.source = source
        self.duration = duration
        self.on_frame = on_frame
        self.on_progress = on_progress
        self.on_done = on_done
        self.on_error = on_error
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def run(self):
        try:
            self._run_inner()
        except Exception as e:
            self.on_error(f"{type(e).__name__}: {e}")

    def _run_inner(self):
        is_video_file = isinstance(self.source, str)
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.on_error(f"Impossibile aprire la sorgente video: {self.source}")
            return

        if not is_video_file:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            fps_eff = 30.0
        else:
            fps_eff = cap.get(cv2.CAP_PROP_FPS) or 30.0

        extractor = FaceFeatureExtractor()
        frames = []
        start = time.time()
        frame_idx = 0
        try:
            while not self._stop.is_set():
                if is_video_file:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    ts = frame_idx / fps_eff
                    frame_idx += 1
                else:
                    ts = time.time() - start
                    if ts >= self.duration:
                        break
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    frame = cv2.flip(frame, 1)

                feat = extractor.process_frame(frame, timestamp=ts)
                frames.append(feat)
                self.on_frame(frame, feat)
                self.on_progress(ts, self.duration if not is_video_file else frame_idx)
        finally:
            cap.release()
            extractor.close()

        self.on_done(frames)


# -----------------------------------------------------------------------------
# Mixin: schermata che ha preview webcam embedded
# -----------------------------------------------------------------------------

class WebcamPreview(ctk.CTkFrame):
    """Riquadro che mostra il flusso webcam con overlay di status."""

    def __init__(self, master, **kwargs):
        super().__init__(master, fg_color="#000000", **kwargs)
        self.label = ctk.CTkLabel(self, text="", fg_color="transparent")
        self.label.pack(expand=True, fill="both", padx=8, pady=8)
        self._photo = None  # mantiene riferimento per evitare GC

    def update_frame(self, bgr_frame: np.ndarray, face_present: bool, ear: float):
        # Overlay HUD
        frame = bgr_frame.copy()
        color = (0, 220, 120) if face_present else (0, 80, 220)
        status = "FACE OK" if face_present else "NO FACE"
        cv2.putText(frame, status, (20, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        if face_present:
            cv2.putText(frame, f"EAR: {ear:.2f}", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)

        # Resize per fit nel widget mantenendo aspect ratio
        widget_w = max(self.winfo_width()  - 16, 320)
        widget_h = max(self.winfo_height() - 16, 240)
        h, w = frame.shape[:2]
        scale = min(widget_w / w, widget_h / h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        frame = cv2.resize(frame, (new_w, new_h))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        self._photo = ImageTk.PhotoImage(img)
        self.label.configure(image=self._photo, text="")

    def clear(self, text: str = "La preview apparirà qui"):
        self.label.configure(image="", text=text,
                              font=ctk.CTkFont(size=14), text_color=COLOR_DIM)
        self._photo = None


# -----------------------------------------------------------------------------
# Schermate
# -----------------------------------------------------------------------------

class HomeScreen(ctk.CTkFrame):
    """Schermata principale con i 3 bottoni d'azione."""

    def __init__(self, master, on_enroll, on_verify_live, on_verify_video, **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)

        title = ctk.CTkLabel(self, text=APP_NAME,
                              font=ctk.CTkFont(size=42, weight="bold"))
        title.pack(pady=(40, 4))
        sub = ctk.CTkLabel(self, text=APP_TAGLINE,
                            font=ctk.CTkFont(size=16), text_color=COLOR_DIM)
        sub.pack(pady=(0, 8))

        explain = ctk.CTkLabel(
            self, justify="center", wraplength=720,
            text=("Riconosce COME ti muovi, non COME appari.\n"
                  "I deepfake copiano l'aspetto, non le dinamiche."),
            font=ctk.CTkFont(size=13), text_color="#cccccc")
        explain.pack(pady=(0, 32))

        cards = ctk.CTkFrame(self, fg_color="transparent")
        cards.pack(pady=12, padx=24)

        self._make_action_card(
            cards, 0, "🎬", "Enroll", "Registra la tua firma\n(2 min webcam)",
            COLOR_SUCCESS, on_enroll)
        self._make_action_card(
            cards, 1, "✅", "Verify Live", "Verifica te stesso\nlive da webcam",
            COLOR_PRIMARY, on_verify_live)
        self._make_action_card(
            cards, 2, "📁", "Verify Video", "Verifica un file\nvideo (.mp4)",
            COLOR_PURPLE, on_verify_video)

    def _make_action_card(self, parent, col, emoji, title, desc, color, command):
        card = ctk.CTkFrame(parent, width=220, height=220, corner_radius=18,
                             fg_color="#2b2b2b", border_width=2,
                             border_color=color)
        card.grid(row=0, column=col, padx=14, pady=8)
        card.grid_propagate(False)

        # Tutto cliccabile: imposto bind anche sul frame
        def click(_=None): command()

        em_lbl = ctk.CTkLabel(card, text=emoji,
                                font=ctk.CTkFont(size=46))
        em_lbl.pack(pady=(28, 8))
        em_lbl.bind("<Button-1>", click)

        t_lbl = ctk.CTkLabel(card, text=title,
                               font=ctk.CTkFont(size=20, weight="bold"))
        t_lbl.pack()
        t_lbl.bind("<Button-1>", click)

        d_lbl = ctk.CTkLabel(card, text=desc, justify="center",
                               text_color=COLOR_DIM,
                               font=ctk.CTkFont(size=12))
        d_lbl.pack(pady=(6, 14))
        d_lbl.bind("<Button-1>", click)

        card.bind("<Button-1>", click)


class RecordScreen(ctk.CTkFrame):
    """Schermata generica usata sia per enroll che per verify live.
    Mostra: webcam preview a sinistra, controlli + risultato a destra."""

    MODE_ENROLL      = "enroll"
    MODE_VERIFY_LIVE = "verify_live"
    MODE_VERIFY_FILE = "verify_file"

    def __init__(self, master, app, mode: str, **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)
        self.app = app
        self.mode = mode
        self.worker: Optional[CaptureWorker] = None
        self.identity_name = "enrico"
        self.duration = 120.0 if mode == self.MODE_ENROLL else 30.0
        self.against_sig_path: Optional[str] = None
        self.against_vec: Optional[np.ndarray] = None
        self.video_path: Optional[str] = None

        # Layout 2 colonne
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(0, weight=1)

        self.preview = WebcamPreview(self)
        self.preview.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")

        self.right = ctk.CTkFrame(self, fg_color="transparent")
        self.right.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")

        self._build_controls()
        self.preview.clear()

    # ----- UI build -----
    def _build_controls(self):
        if self.mode == self.MODE_ENROLL:
            self._build_enroll_controls()
        elif self.mode == self.MODE_VERIFY_LIVE:
            self._build_verify_controls(live=True)
        else:
            self._build_verify_controls(live=False)

    def _build_enroll_controls(self):
        ctk.CTkLabel(self.right, text="🎬 Enroll",
                      font=ctk.CTkFont(size=24, weight="bold")
                      ).pack(anchor="w", pady=(0, 4))
        ctk.CTkLabel(self.right,
                      text="Registra 2 minuti di te che parli naturalmente.\n"
                           "Questo crea la tua firma comportamentale.",
                      justify="left", text_color=COLOR_DIM,
                      font=ctk.CTkFont(size=12)
                      ).pack(anchor="w", pady=(0, 16))

        ctk.CTkLabel(self.right, text="Nome identità",
                      font=ctk.CTkFont(size=12, weight="bold")
                      ).pack(anchor="w")
        self.name_entry = ctk.CTkEntry(self.right, placeholder_text="es. enrico")
        self.name_entry.insert(0, "enrico")
        self.name_entry.pack(fill="x", pady=(2, 12))

        ctk.CTkLabel(self.right, text="Durata (secondi)",
                      font=ctk.CTkFont(size=12, weight="bold")
                      ).pack(anchor="w")
        self.dur_slider = ctk.CTkSlider(self.right, from_=30, to=180,
                                          number_of_steps=15, command=self._update_dur)
        self.dur_slider.set(120)
        self.dur_slider.pack(fill="x", pady=(2, 0))
        self.dur_label = ctk.CTkLabel(self.right, text="120s",
                                        font=ctk.CTkFont(size=11),
                                        text_color=COLOR_DIM)
        self.dur_label.pack(anchor="e", pady=(0, 16))

        self.start_btn = ctk.CTkButton(
            self.right, text="▶  Start Enrollment",
            fg_color=COLOR_SUCCESS, hover_color="#357a38", height=42,
            command=self.start)
        self.start_btn.pack(fill="x", pady=8)

        self.stop_btn = ctk.CTkButton(
            self.right, text="■  Stop", fg_color=COLOR_DANGER,
            hover_color="#a02828", height=36, command=self.stop, state="disabled")
        self.stop_btn.pack(fill="x", pady=4)

        self.progress = ctk.CTkProgressBar(self.right, height=14)
        self.progress.set(0)
        self.progress.pack(fill="x", pady=(20, 4))
        self.progress_label = ctk.CTkLabel(self.right, text="Pronto.",
                                              text_color=COLOR_DIM,
                                              font=ctk.CTkFont(size=11))
        self.progress_label.pack(anchor="w")

        self.result_box = ctk.CTkTextbox(self.right, height=160,
                                            font=ctk.CTkFont(family="Consolas", size=11))
        self.result_box.pack(fill="both", expand=True, pady=(16, 0))
        self.result_box.insert("1.0", "I risultati appariranno qui dopo la registrazione.")
        self.result_box.configure(state="disabled")

    def _build_verify_controls(self, live: bool):
        title = "✅ Verify Live" if live else "📁 Verify Video"
        sub = ("Verifica live di 30s dalla webcam contro una firma."
               if live else
               "Carica un file video (mp4, mov, ...) e verificalo contro una firma.")
        ctk.CTkLabel(self.right, text=title,
                      font=ctk.CTkFont(size=24, weight="bold")
                      ).pack(anchor="w", pady=(0, 4))
        ctk.CTkLabel(self.right, text=sub, justify="left",
                      text_color=COLOR_DIM, font=ctk.CTkFont(size=12)
                      ).pack(anchor="w", pady=(0, 16))

        ctk.CTkLabel(self.right, text="Firma contro cui verificare",
                      font=ctk.CTkFont(size=12, weight="bold")
                      ).pack(anchor="w")
        sigs = self._list_signatures()
        self.sig_var = ctk.StringVar(value=sigs[0] if sigs else "(nessuna firma trovata)")
        self.sig_menu = ctk.CTkOptionMenu(self.right, values=sigs or ["(vuoto)"],
                                            variable=self.sig_var)
        self.sig_menu.pack(fill="x", pady=(2, 12))

        if not live:
            ctk.CTkLabel(self.right, text="File video",
                          font=ctk.CTkFont(size=12, weight="bold")
                          ).pack(anchor="w")
            self.video_btn = ctk.CTkButton(
                self.right, text="📂 Scegli file...",
                command=self._pick_video, fg_color="#424242",
                hover_color="#5a5a5a")
            self.video_btn.pack(fill="x", pady=(2, 4))
            self.video_label = ctk.CTkLabel(self.right, text="(nessun file)",
                                               text_color=COLOR_DIM,
                                               font=ctk.CTkFont(size=11))
            self.video_label.pack(anchor="w", pady=(0, 12))

        self.start_btn = ctk.CTkButton(
            self.right,
            text="▶  Start Verify",
            fg_color=COLOR_PRIMARY,
            hover_color="#1565c0",
            height=42, command=self.start)
        self.start_btn.pack(fill="x", pady=8)

        self.stop_btn = ctk.CTkButton(
            self.right, text="■  Stop", fg_color=COLOR_DANGER,
            hover_color="#a02828", height=36, command=self.stop, state="disabled")
        self.stop_btn.pack(fill="x", pady=4)

        self.progress = ctk.CTkProgressBar(self.right, height=14)
        self.progress.set(0)
        self.progress.pack(fill="x", pady=(20, 4))
        self.progress_label = ctk.CTkLabel(self.right, text="Pronto.",
                                              text_color=COLOR_DIM,
                                              font=ctk.CTkFont(size=11))
        self.progress_label.pack(anchor="w")

        # Display risultato grosso
        self.score_label = ctk.CTkLabel(
            self.right, text="—", font=ctk.CTkFont(size=56, weight="bold"))
        self.score_label.pack(pady=(20, 0))
        self.verdict_label = ctk.CTkLabel(
            self.right, text="", font=ctk.CTkFont(size=18, weight="bold"))
        self.verdict_label.pack()

        self.result_box = ctk.CTkTextbox(self.right, height=120,
                                            font=ctk.CTkFont(family="Consolas", size=11))
        self.result_box.pack(fill="both", expand=True, pady=(12, 0))

    # ----- Helpers -----
    def _update_dur(self, v):
        self.duration = float(v)
        self.dur_label.configure(text=f"{int(v)}s")

    def _list_signatures(self):
        return sorted([p.stem.replace(".signature", "")
                        for p in SIGNATURES_DIR.glob("*.signature.json")])

    def _pick_video(self):
        path = filedialog.askopenfilename(
            title="Scegli un file video",
            filetypes=[("Video", "*.mp4 *.mov *.avi *.mkv *.webm"),
                        ("Tutti i file", "*.*")])
        if path:
            self.video_path = path
            self.video_label.configure(text=Path(path).name, text_color="#ffffff")

    # ----- Start / Stop -----
    def start(self):
        if self.mode == self.MODE_ENROLL:
            self.identity_name = self.name_entry.get().strip() or "anon"
            source = 0
            duration = self.duration
        elif self.mode == self.MODE_VERIFY_LIVE:
            if not self._load_against():
                return
            source = 0
            duration = 30.0
        else:
            if not self.video_path:
                messagebox.showwarning("Manca il video",
                                          "Scegli prima un file video.")
                return
            if not self._load_against():
                return
            source = self.video_path
            duration = 0.0  # ignorato

        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.progress.set(0)
        self.progress_label.configure(text="Inizializzazione...")
        if hasattr(self, "score_label"):
            self.score_label.configure(text="—", text_color="#ffffff")
            self.verdict_label.configure(text="")

        self.worker = CaptureWorker(
            source=source,
            duration=duration,
            on_frame    = self._cb_frame,
            on_progress = self._cb_progress,
            on_done     = self._cb_done,
            on_error    = self._cb_error,
        )
        self.worker.start()

    def stop(self):
        if self.worker:
            self.worker.stop()
        self.stop_btn.configure(state="disabled")

    def _load_against(self) -> bool:
        sig_name = self.sig_var.get()
        if sig_name in ("(vuoto)", "(nessuna firma trovata)"):
            messagebox.showwarning("Nessuna firma",
                                      "Non hai ancora fatto un enrollment.")
            return False
        path = SIGNATURES_DIR / f"{sig_name}.signature.json"
        try:
            sig = load_signature(str(path))
            self.against_vec = signature_to_vector(sig)
            self.against_sig_path = str(path)
            return True
        except Exception as e:
            messagebox.showerror("Errore", f"Non riesco a caricare la firma: {e}")
            return False

    # ----- Callbacks dal worker (chiamati da thread non-UI, scheduliamo su UI) -----
    def _cb_frame(self, frame, feat):
        ear = (feat.left_ear + feat.right_ear) / 2.0 if feat.face_present else 0.3
        self.after(0, lambda: self.preview.update_frame(frame, feat.face_present, ear))

    def _cb_progress(self, elapsed, total):
        if self.mode == self.MODE_VERIFY_FILE:
            # Per video file, total e' il numero di frame letto. Mostriamo solo elapsed.
            self.after(0, lambda: self.progress_label.configure(
                text=f"Processati {int(total)} frame ({elapsed:.1f}s di video)"))
            self.after(0, lambda: self.progress.set(min(elapsed / 30.0, 0.99)))
            return
        pct = min(elapsed / max(total, 1e-3), 1.0)
        self.after(0, lambda: self.progress.set(pct))
        self.after(0, lambda: self.progress_label.configure(
            text=f"{elapsed:.0f}s / {int(total)}s"))

    def _cb_done(self, frames):
        self.after(0, lambda: self._finalize(frames))

    def _cb_error(self, msg):
        self.after(0, lambda: self._on_error(msg))

    # ----- Finalizzazione -----
    def _finalize(self, frames):
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        try:
            sig = aggregate_signature(frames, fs=30.0)
        except ValueError as e:
            self._on_error(str(e))
            return

        if self.mode == self.MODE_ENROLL:
            out = SIGNATURES_DIR / f"{self.identity_name}.signature.json"
            save_signature(sig, str(out))
            self.progress.set(1.0)
            self.progress_label.configure(text=f"Salvata: {out}")
            text = (
                f"  ENROLLMENT COMPLETATO: {self.identity_name}\n"
                f"  Durata effettiva : {sig['duration_sec']:.1f}s\n"
                f"  Frame con volto  : {sig['n_frames_valid']}/{sig['n_frames_total']}\n"
                f"  FPS effettivi    : {sig['fps_effective']:.1f}\n"
                f"  Blink rate       : {sig['blink']['rate_per_min']:.1f}/min\n"
                f"  Blink dur. media : {sig['blink']['duration_mean_sec']*1000:.0f}ms\n"
                f"  Yaw range        : {sig['head_pose']['yaw_range']:.1f} gradi\n"
                f"  Saccade rate     : {sig['gaze']['saccade_rate_per_sec']:.2f}/s\n"
                f"  Gaze entropy     : {sig['gaze']['gaze_entropy_bits']:.2f} bit\n"
                f"\n  Signature -> {out}\n"
            )
            self.result_box.configure(state="normal")
            self.result_box.delete("1.0", "end")
            self.result_box.insert("1.0", text)
            self.result_box.configure(state="disabled")
            self.app.refresh_signatures()
        else:
            v_test = signature_to_vector(sig)
            d = weighted_mahalanobis(self.against_vec, v_test, SIGMA_REF)
            score = distance_to_score(d, dim=len(v_test))
            z = per_feature_z(self.against_vec, v_test, SIGMA_REF)

            verdict = ("MATCH"     if score >= 70 else
                       "SOSPETTO"  if score >= 40 else
                       "MISMATCH")
            color = (COLOR_SUCCESS if verdict == "MATCH" else
                     COLOR_WARNING if verdict == "SOSPETTO" else
                     COLOR_DANGER)
            self.score_label.configure(text=f"{score:.0f}", text_color=color)
            self.verdict_label.configure(text=verdict, text_color=color)
            self.progress.set(1.0)
            self.progress_label.configure(text="Verifica completata.")

            order = np.argsort(-np.abs(z))[:10]
            lines = ["Top feature divergenti (|z|=quanto differiscono):\n"]
            for i in order:
                lines.append(f"  {FEATURE_NAMES[i]:<25} z={z[i]:+5.2f}")
            self.result_box.configure(state="normal")
            self.result_box.delete("1.0", "end")
            self.result_box.insert("1.0", "\n".join(lines))
            self.result_box.configure(state="disabled")

    def _on_error(self, msg):
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.progress_label.configure(text=f"Errore: {msg}", text_color=COLOR_DANGER)
        messagebox.showerror("Errore", msg)


class SignaturesScreen(ctk.CTkFrame):
    """Lista delle firme salvate, con dettaglio."""

    def __init__(self, master, **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)

        ctk.CTkLabel(self, text="My Signatures",
                      font=ctk.CTkFont(size=28, weight="bold")
                      ).pack(anchor="w", padx=24, pady=(20, 4))
        ctk.CTkLabel(self,
                      text="Tutte le firme registrate. Click su una per i dettagli.",
                      text_color=COLOR_DIM, font=ctk.CTkFont(size=12)
                      ).pack(anchor="w", padx=24)

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=24, pady=16)
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        self.list_frame = ctk.CTkScrollableFrame(body, label_text="Firme")
        self.list_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        self.detail = ctk.CTkTextbox(body, font=ctk.CTkFont(family="Consolas", size=11))
        self.detail.grid(row=0, column=1, sticky="nsew")
        self.detail.insert("1.0", "Seleziona una firma a sinistra.")
        self.detail.configure(state="disabled")

        self.refresh()

    def refresh(self):
        for w in self.list_frame.winfo_children():
            w.destroy()
        sigs = sorted(SIGNATURES_DIR.glob("*.signature.json"))
        if not sigs:
            ctk.CTkLabel(self.list_frame,
                          text="(nessuna firma — fai un enrollment dalla Home)",
                          text_color=COLOR_DIM, font=ctk.CTkFont(size=11)
                          ).pack(padx=8, pady=8)
            return
        for path in sigs:
            name = path.stem.replace(".signature", "")
            btn = ctk.CTkButton(
                self.list_frame, text=f"  {name}",
                anchor="w", fg_color="#2b2b2b", hover_color="#3a3a3a",
                command=lambda p=path: self._show(p))
            btn.pack(fill="x", padx=4, pady=2)

    def _show(self, path: Path):
        try:
            sig = load_signature(str(path))
        except Exception as e:
            self.detail.configure(state="normal")
            self.detail.delete("1.0", "end")
            self.detail.insert("1.0", f"Errore: {e}")
            self.detail.configure(state="disabled")
            return

        text = json.dumps(sig, indent=2)
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", text)
        self.detail.configure(state="disabled")


class AboutScreen(ctk.CTkFrame):
    def __init__(self, master, **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)
        ctk.CTkLabel(self, text="About",
                      font=ctk.CTkFont(size=28, weight="bold")
                      ).pack(anchor="w", padx=24, pady=(20, 4))

        text = (
            "AUTHENTIC.ME è un prototipo di anti-deepfake comportamentale.\n\n"
            "Estrae una firma dinamica del tuo viso (ritmo dei blink, oscillazione "
            "della testa, micro-saccadi degli occhi, firma spettrale dei movimenti) "
            "e la usa per verificare se un video sei davvero tu.\n\n"
            "I deepfake odierni copiano benissimo l'aspetto STATICO della faccia, "
            "ma le DINAMICHE temporali (timing dei blink, riflesso vestibulo-oculare) "
            "sono ancora un disastro a falsificare.\n\n"
            "Hardware necessario: solo una webcam.\n"
            "Privacy: tutta l'inferenza è locale, niente cloud.\n\n"
            "Paper di riferimento:\n"
            "  • Selfie-Capture Dynamics as Auxiliary Signal Against Deepfakes\n"
            "    arXiv:2605.00218 (Maggio 2026)\n"
            "  • TRIBE v2: A foundation model for in-silico neuroscience\n"
            "    arXiv:2605.04326\n"
            "  • Real-Time Eye Blink Detection using Facial Landmarks\n"
            "    Soukupová & Čech, 2016\n\n"
            "Licenza: MIT.\n"
            "Repository: https://github.com/<tuo-username>/authenticme"
        )
        box = ctk.CTkTextbox(self, font=ctk.CTkFont(size=13))
        box.pack(fill="both", expand=True, padx=24, pady=16)
        box.insert("1.0", text)
        box.configure(state="disabled")


# -----------------------------------------------------------------------------
# Applicazione principale
# -----------------------------------------------------------------------------

class App(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title(APP_NAME)
        self.geometry("1100x720")
        self.minsize(960, 600)

        # Sidebar
        self.sidebar = ctk.CTkFrame(self, width=200, corner_radius=0,
                                       fg_color="#1e1e1e")
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        ctk.CTkLabel(self.sidebar, text="🛡️",
                      font=ctk.CTkFont(size=36)).pack(pady=(24, 0))
        ctk.CTkLabel(self.sidebar, text=APP_NAME,
                      font=ctk.CTkFont(size=14, weight="bold")
                      ).pack(pady=(4, 24))

        self.nav_buttons = {}
        for key, label in [("home", "🏠  Home"),
                             ("signatures", "💾  Signatures"),
                             ("about", "ℹ️  About")]:
            btn = ctk.CTkButton(
                self.sidebar, text=label, anchor="w",
                fg_color="transparent", hover_color="#2b2b2b",
                height=40, font=ctk.CTkFont(size=14),
                command=lambda k=key: self.show(k))
            btn.pack(fill="x", padx=8, pady=2)
            self.nav_buttons[key] = btn

        ctk.CTkLabel(self.sidebar, text="v0.1.0 — MIT",
                      text_color=COLOR_DIM, font=ctk.CTkFont(size=10)
                      ).pack(side="bottom", pady=12)

        # Main content area
        self.main = ctk.CTkFrame(self, fg_color="transparent")
        self.main.pack(side="right", fill="both", expand=True)

        self.screens = {}
        self.current_screen = None
        self.show("home")

    def show(self, key: str):
        # rimuove vecchia
        if self.current_screen:
            self.current_screen.pack_forget()

        # crea fresh (alcune schermate hanno worker da non riusare)
        if key == "home":
            screen = HomeScreen(
                self.main,
                on_enroll       = lambda: self.show("enroll"),
                on_verify_live  = lambda: self.show("verify_live"),
                on_verify_video = lambda: self.show("verify_video"),
            )
        elif key == "enroll":
            screen = RecordScreen(self.main, self, RecordScreen.MODE_ENROLL)
        elif key == "verify_live":
            screen = RecordScreen(self.main, self, RecordScreen.MODE_VERIFY_LIVE)
        elif key == "verify_video":
            screen = RecordScreen(self.main, self, RecordScreen.MODE_VERIFY_FILE)
        elif key == "signatures":
            screen = SignaturesScreen(self.main)
        elif key == "about":
            screen = AboutScreen(self.main)
        else:
            return

        screen.pack(fill="both", expand=True)
        self.current_screen = screen
        self._update_nav_highlight(key)

    def _update_nav_highlight(self, key: str):
        # mappa enroll/verify_live/verify_video -> home (per highlight)
        highlight = key if key in self.nav_buttons else "home"
        for k, btn in self.nav_buttons.items():
            if k == highlight:
                btn.configure(fg_color="#2b2b2b")
            else:
                btn.configure(fg_color="transparent")

    def refresh_signatures(self):
        """Chiamata dopo un enrollment per ricaricare la lista in Signatures."""
        if isinstance(self.current_screen, SignaturesScreen):
            self.current_screen.refresh()


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
