<!-- 🌐 [English](README.md) · [한국어](README.ko.md) -->

# Meeting Minutes Pipeline (Web UI)

> 🌐 [English](README.md) · [한국어](README.ko.md)

A personal pipeline that turns audio into meeting minutes, run and controlled from the browser.
**Transcribe: mlx-whisper** → **Diarize: pyannote** → **Merge** → **Summarize: mlx-lm**.

## Setup (one time)

```zsh
./setup.sh
```

pyannote is a gated model, so once:

1. Log in at https://huggingface.co → accept the terms for `pyannote/speaker-diarization-community-1`
2. Settings → Access Tokens (https://huggingface.co/settings/tokens) → create a **read** token
3. Register the token — either:
   - **`.env` file** (recommended): `echo 'HF_TOKEN=hf_xxx' > .env` in the project root → loaded automatically by `run.sh`
   - or shell env: `echo 'export HF_TOKEN="hf_xxx"' >> ~/.zshrc && source ~/.zshrc`

> `.env` is listed in `.gitignore` and is never committed (prevents token leaks).

## Run

```zsh
./run.sh                 # → http://127.0.0.1:8585  (dev: auto-reload on code save)
RELOAD=0 ./run.sh        # production mode (no auto-reload)
PORT=9000 ./run.sh       # change the port
```

The top navigation shows the status of ffmpeg / whisper / pyannote / mlx-lm / HF token.
Use the toggle at the top-right to switch the UI between English and Korean.

## Usage

**Live recording**: "Start recording" → partial transcription appears like subtitles at the
chosen interval (15s default / 30s / 60s; temporary, no diarization).
Stopping automatically runs the full pipeline. Check "include system audio" to also capture
meeting sound (Zoom, etc.) via screen/tab share (when sharing a tab you must check "share audio").
The partial transcript is saved to `live.txt`.

**File upload**:

1. Drag-and-drop audio (m4a/mp3/wav/mp4, etc.) → the full pipeline runs automatically
2. Run/re-run each step from its card (e.g. re-summarize with a different prompt)
3. View via the transcript (by speaker) / summary / log tabs, and download the files

**Progress / Stop**:

- Each step card shows a **progress bar**. Diarization breaks out its internal sub-steps
  (segmentation · speaker_counting · embeddings · discrete_diarization) separately with
  ✓ / progress% / waiting; transcription and summarization also show progress (or an estimate).
- While a job is running, a **"■ Stop"** button appears. It cooperatively stops the current
  step and skips the remaining ones (status: cancelled).

Options: number of speakers (improves accuracy if known), Whisper model (turbo/accuracy),
summary LLM (14B/7B), technical-term initial prompt, summary prompt, and **diarization MPS (GPU)**
(on by default — uncheck to fall back to CPU if it is unstable).

## Layout

```
app/
  main.py        # FastAPI server (REST API)
  jobs.py        # job queue (single worker — memory safety, state persistence, progress/cancel)
  pipeline.py    # normalize → transcribe → diarize → merge → summarize
  live.py        # live-recording partial transcription
  static/index.html  # web UI
data/jobs/<id>/  # per-job artifacts (audio.wav, whisper.json, diarization.json,
                 #  transcript.txt/json, summary.md, job.log)
```

## Models & versions

| Stage | Model (default → alternative) |
|---|---|
| Transcribe | `mlx-community/whisper-large-v3-turbo` → `mlx-community/whisper-large-v3-mlx` |
| Diarize | `pyannote/speaker-diarization-community-1` (gated) |
| Summarize | `mlx-community/Qwen2.5-14B-Instruct-4bit` → `mlx-community/Qwen2.5-7B-Instruct-4bit` |

Verified environment (Apple Silicon, MPS):

| Package | Version |
|---|---|
| Python | 3.11.15 |
| mlx / mlx-whisper / mlx-lm | 0.31.2 / 0.4.3 / 0.31.3 |
| pyannote.audio | 4.0.4 |
| torch / torchaudio | 2.12.0 / 2.11.0 |
| fastapi / uvicorn | 0.136.3 / 0.49.0 |

> Whisper and the summary LLM run on the GPU via MLX; diarization uses MPS by default (CPU fallback).
> `requirements.txt` is unpinned — these are the versions this build was verified against.

## Troubleshooting

| Symptom | Fix |
|---|---|
| pyannote `Could not download` / `gated` | Accept the model terms on HF and reissue a read token; check `HF_TOKEN` in `.env` |
| token in `.env` not picked up | Run via `run.sh` (not loaded when launching uvicorn directly); restart the server |
| diarization MPS error | Uncheck MPS in the upload options (use CPU); the log notes the automatic fallback |
| diarization very slow | On CPU the embeddings step is long — enable the MPS (GPU) option to speed it up |
| memory tight | Jobs run sequentially. Pick the 7B LLM instead of 14B |
| first run very slow | Models are downloading — watch progress in the log tab |
