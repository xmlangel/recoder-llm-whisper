"""실시간 녹음: 브라우저 webm 청크 수신 + 30초 단위 부분 전사.

부분 전사는 임시 자막용(화자 분리 없음). 녹음 종료 시 recording.webm → input.webm으로
넘겨 정식 파이프라인이 최종 회의록을 생성한다.
"""
from __future__ import annotations

import subprocess
import threading
from pathlib import Path

from .jobs import manager

_mlx_lock = threading.Lock()          # 부분 전사 동시 실행 방지
_state: dict[str, dict] = {}          # jid → {"processed", "lines", "busy", "error"}


def _st(jid: str) -> dict:
    return _state.setdefault(
        jid, {"processed": 0.0, "lines": [], "busy": False, "error": None})


def get_state(jid: str) -> dict:
    s = _state.get(jid)
    if not s:
        return {"processed": 0.0, "lines": [], "busy": False, "error": None}
    return {k: s[k] for k in ("processed", "lines", "busy", "error")}


def append_chunk(jid: str, data: bytes):
    with open(manager.job_dir(jid) / "recording.webm", "ab") as f:
        f.write(data)


def schedule_transcribe(jid: str, opts: dict):
    st = _st(jid)
    if st["busy"]:
        return  # 다음 청크 때 밀린 구간까지 한꺼번에 처리
    st["busy"] = True
    threading.Thread(target=_work, args=(jid, opts), daemon=True).start()


def _work(jid: str, opts: dict):
    st = _st(jid)
    try:
        d = manager.job_dir(jid)
        rec = d / "recording.webm"
        if not rec.exists():
            return
        start = st["processed"]
        tail = d / "live-tail.wav"
        # processed 이후 구간만 16kHz mono wav로 추출
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", str(rec), "-ss", f"{start:.2f}",
             "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(tail)],
            capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg: {r.stderr[-300:]}")
        tail_dur = max(0.0, (tail.stat().st_size - 44) / 32000.0)  # 16k*2byte
        if tail_dur < 1.0:
            return
        with _mlx_lock:
            import mlx_whisper
            res = mlx_whisper.transcribe(
                str(tail),
                path_or_hf_repo=opts.get("whisper_model")
                    or "mlx-community/whisper-large-v3-turbo",
                language=opts.get("language") or "ko",
                initial_prompt=opts.get("terms") or None,
                verbose=False,
            )
        text = (res.get("text") or "").strip()
        if text:
            m, s = divmod(int(start), 60)
            st["lines"].append(f"[{m}:{s:02d}] {text}")
        st["processed"] = start + tail_dur
        st["error"] = None
    except Exception as e:
        st["error"] = str(e)[:300]
    finally:
        st["busy"] = False


def finalize(jid: str) -> bool:
    """녹음 종료: recording.webm → input.webm, 라이브 자막 저장."""
    d = manager.job_dir(jid)
    rec = d / "recording.webm"
    if not rec.exists():
        return False
    rec.rename(d / "input.webm")
    (d / "live-tail.wav").unlink(missing_ok=True)
    st = _state.pop(jid, None)
    if st and st["lines"]:
        (d / "live.txt").write_text("\n".join(st["lines"]), encoding="utf-8")
    return True
