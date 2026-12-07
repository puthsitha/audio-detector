<div align="center">

<img src="docs/assets/logo.svg" alt="VoiceCast — Local Audio Character Detector" width="380" />

<br /><br />

**Privacy-first, 100% local full-stack AI app for multi-speaker diarization, gender &amp; age classification, interactive waveform preview, and one-click voice clip export.**

<p>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/React_18-TypeScript-61DAFB?style=flat-square&logo=react&logoColor=111827" alt="React 18 + TypeScript" />
  <img src="https://img.shields.io/badge/PyTorch-Apple_Silicon_MPS-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch MPS" />
  <img src="https://img.shields.io/badge/Diarization-pyannote_3.1-6366F1?style=flat-square" alt="pyannote 3.1" />
  <img src="https://img.shields.io/badge/Age_%26_Gender-wav2vec2-8B5CF6?style=flat-square" alt="wav2vec2" />
  <img src="https://img.shields.io/badge/Privacy-100%25_Local-10B981?style=flat-square" alt="100% Local" />
</p>

<p>
  <a href="#-web-app-preview">Screenshot</a> ·
  <a href="#-key-features">Features</a> ·
  <a href="#-pipeline-architecture">Architecture</a> ·
  <a href="#-quick-start">Quick Start</a> ·
  <a href="#-rest-api-overview">API</a> ·
  <a href="#-testing--verification">Testing</a>
</p>

</div>

---

## 📸 Web App Preview

<div align="center">
  <img src="docs/assets/screenshot-dashboard.png" alt="VoiceCast Results Dashboard showing 2 detected speakers, gender and age badges, interactive SVG waveform scrubbers, editable character names, and WAV/MP3/ZIP download actions" width="100%" />
  <p><sub><b>Results Dashboard:</b> 2 detected speakers separated via <code>pyannote 3.1</code>, classified with <code>wav2vec2</code>, previewed on interactive SVG waveform scrubbers, renamed inline (<code>Narrator</code>), and exported as <code>.wav</code>, <code>.mp3</code>, or a <code>.zip</code> archive.</sub></p>
</div>

---

## ✨ Key Features

| Capability | Description |
| :--- | :--- |
| **Multi-Speaker Diarization** | Powered by [`pyannote/speaker-diarization-3.1`](https://huggingface.co/pyannote/speaker-diarization-3.1) + [`pyannote/segmentation-3.0`](https://huggingface.co/pyannote/segmentation-3.0), with automatic local fallback (**Silero VAD + SpeechBrain ECAPA-TDNN + Agglomerative Clustering**) if gated HF access is unavailable. |
| **Gender &amp; Age Classification** | Uses [`audeering/wav2vec2-large-robust-24-ft-age-gender`](https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender) across multiple segments with duration-weighted averaging. Maps predicted age (0–100) and child probability to **`Young`** (child or &lt; 22), **`Adult`** (22–54), and **`Old`** (&ge; 55). |
| **Interactive SVG Waveform Player** | Custom Web Audio API waveform decoder and clickable scrubber per character, plus a toggle between **Full Combined Voice** and **Clean 5–15s Clip** with speaking timestamps. |
| **VoxCPM2-Ready Clean Clips** | Automatically identifies each speaker's cleanest, non-overlapping **5–15s** window (ideal as reference audio for downstream voice cloning such as VoxCPM2). |
| **One-Click Downloads &amp; Renaming** | Rename any character inline (e.g., `Character 1` → `Narrator`) before downloading `.wav`, `.mp3`, or **Download All (`.zip`)** straight to your local `Downloads` folder via `Content-Disposition: attachment`. |
| **16 GB RAM &amp; Apple Silicon Tuned** | Accelerates inference on **Apple Silicon MPS** (with safe CPU fallback) and runs diarization and classification **sequentially** with explicit `del`, `gc.collect()`, and `torch.mps.empty_cache()` between stages. |

---

## 🧠 Pipeline Architecture

```mermaid
flowchart LR
    A["Upload Audio<br/>(.mp3 .wav .m4a .flac .ogg .aac .webm)"] --> B["FFmpeg Normalize<br/>(16 kHz Mono + Clean PCM)"]
    B --> C["Speaker Diarization<br/>(pyannote 3.1 / Fallback)"]
    C --> D["Memory Release<br/>(del + gc + mps.empty_cache)"]
    D --> E["Age & Gender Model<br/>(audeering wav2vec2)"]
    E --> F["Clip Extraction<br/>(Combined + Clean 5-15s)"]
    F --> G["Playback & Export<br/>(.wav / .mp3 / .zip)"]
```

---

## 🚀 Quick Start

### 1. Prerequisites &amp; Configuration

Ensure `ffmpeg`, `node`, `npm`, and `uv` are installed, then copy `.env.example` to `.env` and add your Hugging Face read token:

```bash
cp .env.example .env
# Edit .env and set HF_TOKEN=hf_...
```

> **Note:** Never commit `.env` (already ignored via `.gitignore`). To use `pyannote/speaker-diarization-3.1`, accept the license terms on Hugging Face for [`pyannote/speaker-diarization-3.1`](https://huggingface.co/pyannote/speaker-diarization-3.1) and [`pyannote/segmentation-3.0`](https://huggingface.co/pyannote/segmentation-3.0).

### 2. Launch Backend &amp; Frontend

Start both the FastAPI server and the React + Vite frontend with a single command:

```bash
./start.sh
```

- **Web App:** [http://127.0.0.1:5173](http://127.0.0.1:5173)
- **FastAPI Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 🔌 REST API Overview

| Method &amp; Endpoint | Purpose |
| :--- | :--- |
| `GET /api/health` | Service status, active compute device (`mps` / `cpu`), and upload limits |
| `POST /api/analyze` | Validate uploaded audio with `ffprobe` and enqueue sequential analysis job |
| `GET /api/jobs/{job_id}` | Poll live pipeline stage, progress %, summary counts, and detected characters |
| `PATCH /api/jobs/{job_id}/characters/{character_id}` | Rename a character and update its sanitized export filename |
| `GET /api/jobs/{job_id}/audio/{character_id}` | Stream isolated character `.wav` (`clip=combined` or `clip=clean`) |
| `GET /api/jobs/{job_id}/download/{character_id}` | Download individual character audio as `.wav` or `.mp3` attachment |
| `GET /api/jobs/{job_id}/download-all` | Bundle and download all character clips as a `.zip` archive |

---

## 🧪 Testing &amp; Verification

### Backend Unit, API &amp; Real Multi-Speaker E2E Tests

```bash
# Run the full suite (includes real .mp3 & .m4a inference synthesized via macOS `say` + ffmpeg)
.venv/bin/pytest -v -s

# Run fast unit & mocked API tests only
.venv/bin/pytest tests/test_audio_utils.py tests/test_classifier.py tests/test_api.py -v
```

### Frontend Typecheck &amp; Production Build

```bash
cd frontend
npm run typecheck
npm run build
```

---

## 📁 Project Structure

```text
.
├── .env                          # Local Hugging Face token (gitignored)
├── .env.example                  # Template environment file
├── .gitignore
├── pyproject.toml                # Python 3.11+ uv project & dependency specification
├── start.sh                      # One-command launcher for backend + frontend
├── README.md
├── docs/
│   └── assets/
│       ├── logo.svg              # VoiceCast vector brand logo
│       └── screenshot-dashboard.png  # Verified live Results Dashboard screenshot
├── backend/
│   ├── config.py                 # Env loading, device selection, memory release helpers
│   ├── models.py                 # Pydantic API schemas
│   ├── audio_utils.py            # ffprobe validation, ffmpeg conversion, clip & ZIP utilities
│   ├── diarizer.py               # pyannote 3.1 primary + Silero VAD/SpeechBrain fallback
│   ├── classifier.py             # audeering wav2vec2 gender/age model + bucketing logic
│   ├── pipeline.py               # Sequential memory-managed job runner & persistence
│   └── main.py                   # FastAPI routes, streaming, attachment downloads, CORS
├── frontend/
│   └── src/
│       ├── api.ts
│       ├── types.ts
│       ├── App.tsx
│       └── components/           # DropZone, ProcessingPipeline, SummaryBar, CharacterCard, WaveformPlayer
└── tests/
    ├── conftest.py
    ├── test_audio_utils.py
    ├── test_classifier.py
    ├── test_api.py
    └── test_e2e_real_audio.py
```

---

<details>
<summary><b>🔧 Local Machine Audit &amp; Installed Dependencies</b></summary>

- **System Audited:** macOS 27.2.1 (`arm64` Apple Silicon), 16 GB Unified Memory, 67 GiB free disk space.
- **Already Present:** Homebrew 6.0.10, `ffmpeg` 9.0.2, `ffprobe`, `git` 2.54.0, Node.js v25.9.0, `npm` 11.12.1 (system Python 3.14.4).
- **Installed During Setup:**
  - **`uv` 0.13.8** via Homebrew (`brew install uv`).
  - **Python 3.11.18** pinned inside project-local `.venv/` via `uv python install 3.11 && uv venv --python 3.11 .venv` (system Python untouched).
  - **Backend Python dependencies** in `.venv/` (`torch 2.7.1`, `torchaudio 2.7.1`, `pyannote-audio 3.4.0`, `transformers 4.57.6`, `speechbrain 1.1.2`, `silero-vad 6.3`, `fastapi`, `uvicorn`, `soundfile`, `pytest`, etc.).
  - **Frontend Node dependencies** in `frontend/node_modules/` (React 18, Vite 6, TypeScript 5.7, Tailwind CSS 3.4, `lucide-react`).
  - **Pre-downloaded Hugging Face Models** cached locally:
    - `pyannote/speaker-diarization-3.1` &amp; `pyannote/segmentation-3.0`
    - `audeering/wav2vec2-large-robust-24-ft-age-gender`

</details>
