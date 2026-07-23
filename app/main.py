"""회의록 파이프라인 — 웹 서버 (FastAPI).

실행:  uvicorn app.main:app --host 127.0.0.1 --port 8585
접속:  http://127.0.0.1:8585
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

from fastapi import (FastAPI, File, Form, HTTPException, UploadFile,
                     WebSocket, WebSocketDisconnect)
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from . import live, pipeline, realtime
from .jobs import manager

app = FastAPI(title="회의록 파이프라인")

STATIC = Path(__file__).resolve().parent / "static"

ALLOWED_AUDIO = {".wav", ".mp3", ".m4a", ".mp4", ".aac", ".flac", ".ogg",
                 ".webm", ".mov", ".wma", ".opus"}
ARTIFACTS = {
    "transcript.txt": "text/plain",
    "transcript.json": "application/json",
    "summary.md": "text/markdown",
    "whisper.json": "application/json",
    "diarization.json": "application/json",
    "job.log": "text/plain",
    "live.txt": "text/plain",
}


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    def can_import(mod):
        import importlib.util
        try:
            return importlib.util.find_spec(mod) is not None
        except ModuleNotFoundError:
            return False

    return {
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "mlx_whisper": can_import("mlx_whisper"),
        "pyannote": can_import("pyannote.audio") or can_import("pyannote"),
        "mlx_lm": can_import("mlx_lm"),
        "hf_token": bool(os.environ.get("HF_TOKEN")),
        "defaults": pipeline.DEFAULT_OPTIONS,
        "steps": pipeline.STEPS,
        "step_labels": pipeline.STEP_LABELS,
        "cloud_realtime": realtime.status(),
    }


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), options: str = Form("{}"),
                 autostart: bool = Form(True)):
    ext = Path(file.filename or "audio").suffix.lower()
    if ext not in ALLOWED_AUDIO:
        raise HTTPException(400, f"지원하지 않는 형식: {ext}")
    try:
        opts = json.loads(options)
    except json.JSONDecodeError:
        raise HTTPException(400, "options JSON 파싱 실패")

    meta = manager.create(file.filename, opts)
    dest = manager.job_dir(meta["id"]) / f"input{ext}"
    with dest.open("wb") as f:
        while chunk := await file.read(1 << 20):
            f.write(chunk)

    if autostart:
        meta = manager.enqueue(meta["id"], pipeline.STEPS)
    return meta


@app.get("/api/jobs")
def list_jobs():
    return manager.list()


@app.get("/api/jobs/{jid}")
def get_job(jid: str):
    meta = manager.get(jid)
    if not meta:
        raise HTTPException(404, "작업 없음")
    meta["log"] = manager.log_tail(jid)
    d = manager.job_dir(jid)
    meta["artifacts"] = [a for a in ARTIFACTS if (d / a).exists()]
    return meta


@app.post("/api/jobs/{jid}/run")
def run_job(jid: str, body: dict):
    steps = body.get("steps") or pipeline.STEPS
    if opts := body.get("options"):
        manager.update_options(jid, opts)
    try:
        return manager.enqueue(jid, steps)
    except KeyError:
        raise HTTPException(404, "작업 없음")
    except (RuntimeError, ValueError) as e:
        raise HTTPException(409, str(e))


@app.post("/api/jobs/{jid}/cancel")
def cancel_job(jid: str):
    if not manager.get(jid):
        raise HTTPException(404, "작업 없음")
    if not manager.cancel(jid):
        raise HTTPException(409, "실행 중이거나 대기 중인 작업이 아닙니다")
    return manager.get(jid)


@app.post("/api/jobs/{jid}/live-preview")
def live_preview(jid: str):
    """업로드된 파일을 라이브처럼 윈도우 단위로 전사 스트리밍 시작."""
    meta = manager.get(jid)
    if not meta:
        raise HTTPException(404, "작업 없음")
    live.schedule_file_stream(jid, meta["options"])
    return {"ok": True}


@app.post("/api/jobs/{jid}/options")
def set_options(jid: str, body: dict):
    try:
        return manager.update_options(jid, body)
    except KeyError:
        raise HTTPException(404, "작업 없음")


@app.delete("/api/jobs/{jid}")
def delete_job(jid: str):
    try:
        if not manager.delete(jid):
            raise HTTPException(404, "작업 없음")
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    live.cleanup(jid)          # 라이브 SSE 자료구조(_state/_events/_finalized) 회수
    return {"ok": True}


# ── 실시간 녹음 ────────────────────────────────────────────

@app.post("/api/record/start")
def record_start(body: dict | None = None):
    import time as _t
    body = body or {}
    name = body.get("name") or _t.strftime("녹음 %Y-%m-%d %H시%M분")
    return manager.create(name, body.get("options") or {})


@app.post("/api/record/{jid}/chunk")
async def record_chunk(jid: str, file: UploadFile = File(...)):
    meta = manager.get(jid)
    if not meta:
        raise HTTPException(404, "작업 없음")
    live.append_chunk(jid, await file.read())
    # 클라우드 실시간 번역 모드(live_stt=false)면 녹음(webm)만 쌓고 로컬 전사는 생략.
    # 자막은 클라우드 WS 가 담당한다. 기본(로컬)은 그대로 전사 스케줄.
    if meta["options"].get("live_stt", True):
        live.schedule_transcribe(jid, meta["options"])
    return {"ok": True}


@app.get("/api/record/{jid}/live")
def record_live(jid: str):
    return live.get_state(jid)


@app.get("/api/record/{jid}/live/stream")
def record_live_stream(jid: str):
    """SSE 푸시: 라이브 상태가 바뀔 때마다 즉시 흘려보낸다(3초 폴링 대체).

    프런트가 이걸 구독하면 서버에 결과가 생기는 즉시 화면에 반영된다.
    프록시 버퍼링을 막기 위해 X-Accel-Buffering 헤더를 끈다.
    """
    return StreamingResponse(
        live.stream_events(jid),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                 "Connection": "keep-alive"},
    )


@app.post("/api/record/{jid}/stop")
def record_stop(jid: str, body: dict | None = None):
    meta = manager.get(jid)
    if not meta:
        raise HTTPException(404, "작업 없음")
    if not live.finalize(jid):
        raise HTTPException(409, "녹음 데이터가 없습니다")
    if (body or {}).get("autostart", True):
        meta = manager.enqueue(jid, pipeline.STEPS)
    return meta


# ── 클라우드 실시간 번역 (옵션, co-translator 구조) ──────────────

@app.websocket("/api/realtime/translate")
async def realtime_translate(ws: WebSocket):
    """브라우저 PCM ↔ OpenAI Realtime 번역 브리지. 로컬이 기본, 이건 옵션."""
    await ws.accept()
    target = ws.query_params.get("target", "en")
    source = ws.query_params.get("source") or None
    try:
        await realtime.bridge(ws, target=target, source=source)
    except WebSocketDisconnect:
        pass
    finally:
        try:
            await ws.close()
        except Exception:
            pass


@app.get("/api/jobs/{jid}/artifact/{name}")
def artifact(jid: str, name: str, download: bool = False):
    if name not in ARTIFACTS:
        raise HTTPException(400, "허용되지 않는 파일")
    p = manager.job_dir(jid) / name
    if not p.exists():
        raise HTTPException(404, "파일 없음")
    fname = None
    if download:
        stem = (manager.get(jid) or {}).get("name", jid).rsplit(".", 1)[0]
        # FileResponse(filename=...) 가 비-ASCII 이름을 RFC 5987(filename*=utf-8'')로
        # 안전하게 인코딩한다. 수동 헤더 조립은 한글 파일명에서 latin-1 인코딩 에러(500)를 낸다.
        fname = f"{stem}-{name}"
    return FileResponse(p, media_type=ARTIFACTS[name], filename=fname)
