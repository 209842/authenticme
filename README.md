<div align="center">

# 🛡️ AUTHENTIC.ME

**Behavioral Anti-Deepfake — riconosce *come ti muovi*, non *come appari*.**

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-orange.svg)](https://github.com/google/mediapipe)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Made with CustomTkinter](https://img.shields.io/badge/GUI-CustomTkinter-success)](https://github.com/TomSchimansky/CustomTkinter)
[![Status](https://img.shields.io/badge/status-prototype-red.svg)]()

*I deepfake copiano benissimo l'aspetto statico del viso. Ma le dinamiche temporali — ritmo dei blink, micro-saccadi, riflesso vestibolo-oculare — sono ancora un disastro a falsificare. AUTHENTIC.ME estrae questa "firma comportamentale" e la usa per verificarti.*

</div>

---

## 🎯 What it does

1. **Enrollment (2 minuti)** — Ti registri davanti alla webcam parlando naturalmente. Il sistema estrae la tua **firma dinamica**: 47 feature numeriche che descrivono come muovi il viso, gli occhi, la testa.
2. **Verify (30 sec)** — Verifichi un video (live o file `.mp4`) contro la tua firma. Score 0-100 e verdetto **MATCH / SOSPETTO / MISMATCH**.
3. **Catch deepfake** — i video falsificati con tool come Roop/DeepFaceLab mantengono l'aspetto ma rovinano le dinamiche, e il sistema li becca.

## ✨ Features

- 🎛️ **GUI moderna** con CustomTkinter (dark mode, cross-platform)
- 📷 **Hardware: solo webcam** — niente sensori speciali, niente cloud
- 🔒 **Privacy-first** — tutta l'inferenza è on-device, le firme restano locali
- 🧮 **47 feature interpretabili** (non un blackbox): blink rate, head pose dynamics, gaze entropy, firma spettrale FFT
- 📊 **Spiegabilità** — il verdetto include sempre le top-10 feature che hanno contribuito
- 🪶 **Leggero** — ~600KB di codice Python puro, zero modelli da scaricare oltre a MediaPipe

## 🚀 Quick Start

### Requisiti
- Python 3.10, 3.11 o 3.12 (MediaPipe non supporta ancora 3.13+ su Windows)
- Una webcam

### Installazione
```bash
git clone https://github.com/<tuo-username>/authenticme.git
cd authenticme
pip install -r requirements.txt
```

### Avvia la GUI
```bash
python app.py
```

Oppure su Windows fai doppio click su `START_GUI.bat`.

---

## 🖼️ Demo (placeholder)

> *(Aggiungi qui la GIF / screenshot dopo aver fatto un primo enrollment)*

| Home | Enrollment | Verify result |
|---|---|---|
| ![home](docs/screenshot-home.png) | ![enroll](docs/screenshot-enroll.png) | ![verify](docs/screenshot-verify.png) |

---

## 🔬 Come funziona

### La firma comportamentale (47 numeri)

| Famiglia | Numero feature | Cosa cattura |
|---|---|---|
| **Blink** | 6 | rate per minuto, durata media, varianza intervallo, asimmetria L/R |
| **Head pose** | 6 | std e range di pitch/yaw/roll (oscillazione testa) |
| **Gaze** | 3 | saccade rate, gaze entropy, correlazione testa-occhi (VOR personale) |
| **Spettrale** | 32 | FFT dei movimenti su 8 bande, per 4 segnali (EAR, pitch, yaw, MAR) |

### Pipeline
```
webcam → MediaPipe FaceMesh (478 landmark) → feature per frame → aggregazione → firma JSON
                                                                              ↓
                       distanza Mahalanobis pesata → score 0-100 → MATCH/SOSPETTO/MISMATCH
```

### Perché funziona contro i deepfake
- I deepfake current-gen (Roop, DeepFaceLab, SimSwap) **mantengono l'aspetto** ma:
  - Non riproducono il **timing dei blink** (intervalli tra ammiccamenti sono individuali)
  - Rovinano la **head-eye correlation** (quando giri la testa, gli occhi compensano in modo personale)
  - Hanno una **firma spettrale** del movimento diversa
- I 47 numeri non sono perfetti, ma stanno su lati diversi del confine *aspetto vs comportamento*.

---

## 📂 Struttura del progetto

```
authenticme/
├── app.py              # ⭐ GUI principale (entry point)
├── features.py         # Estrazione feature + aggregazione firma
├── enroll.py           # CLI enrollment (legacy, ora usa la GUI)
├── verify.py           # CLI verify
├── compare.py          # Confronta due firme salvate
├── START_GUI.bat       # Launcher Windows (doppio click)
├── START.bat           # Launcher CLI legacy
├── VERIFY.bat          # Launcher CLI verify
├── FIX_MEDIAPIPE.bat   # Fix versione MediaPipe se rotta
├── requirements.txt
├── README.md
├── LICENSE
└── signatures/         # (gitignored) le tue firme biometriche
```

---

## 🧪 Esperimenti consigliati

### 1. Tu vs te stesso
```bash
python app.py    # Home → Enroll (chiamala "enrico_morning")
# Aspetta qualche ora, poi:
python app.py    # Home → Enroll (chiamala "enrico_evening")
python compare.py signatures/enrico_morning.signature.json signatures/enrico_evening.signature.json
```
**Atteso:** score >70 (sei la stessa persona).

### 2. Tu vs un amico
Fagli fare un enrollment col suo nome. Confronta col tuo:
```bash
python compare.py signatures/enrico.signature.json signatures/marco.signature.json
```
**Atteso:** score <40 (persone diverse).

### 3. Deepfake test (la magia)
1. Genera un deepfake di te stesso con [Roop](https://github.com/s0md3v/roop) (1-click) o [DeepFaceLab](https://github.com/iperov/DeepFaceLab) (più potente)
2. GUI → Verify Video → seleziona il file
3. **Atteso:** score crollato. Il `--explain` ti dice esattamente quali feature dinamiche hanno tradito il deepfake.

---

## 📚 Paper di riferimento

- Rantahalvari et al., *Selfie-Capture Dynamics as Auxiliary Signal Against Deepfakes*, arXiv:2605.00218 (2026)
- d'Ascoli et al., *TRIBE v2: foundation model of vision, audition, and language for in-silico neuroscience*, arXiv:2605.04326 (2026)
- Soukupová & Čech, *Real-Time Eye Blink Detection using Facial Landmarks*, 2016
- Google MediaPipe Face Mesh: <https://developers.google.com/mediapipe/solutions/vision/face_landmarker>

---

## ⚠️ Disclaimer

**Prototipo educativo / di ricerca**. Non usarlo per autenticazione in produzione, finanziaria o di sicurezza:

- Enrollment singolo → varianza intra-persona stimata da letteratura, non personale
- Non testato sistematicamente vs FaceForensics++, DFDC, ecc.
- Le firme comportamentali sono dati biometrici ai sensi GDPR art. 9 — proteggile

## 🤝 Contribuire

Issue e PR sono benvenute. Aree dove c'è ancora lavoro:

- [ ] Enrollment multi-shot per stimare sigma intra-persona
- [ ] Modello learned (TCN o piccolo Transformer su sequenze di landmark)
- [ ] Browser extension (verifica video Twitter/YouTube)
- [ ] Live mode in Zoom/Meet via OBS Virtual Cam
- [ ] C2PA / Content Credentials integration

## 📄 Licenza

MIT — vedi [LICENSE](LICENSE). Usalo, forkalo, vendilo, ma cita il progetto se ti è stato utile.

---

<div align="center">

*Made with ☕ in Italy — 2026*

</div>
