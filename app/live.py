"""실시간 녹음: 브라우저 webm 청크 수신 + 30초 단위 부분 전사.

부분 전사는 임시 자막용(화자 분리 없음). 녹음 종료 시 recording.webm → input.webm으로
넘겨 정식 파이프라인이 최종 회의록을 생성한다.
"""
from __future__ import annotations

import array
import queue
import subprocess
import threading
from collections import Counter
from pathlib import Path

from .jobs import manager

SILENCE_PEAK = 0.02  # 이 피크 진폭(0~1) 미만이면 무음으로 보고 전사 생략
MAX_TAIL = 30.0      # 부분 전사 1회당 최대 처리 길이(초). 재시작 후 누적분 한방 전사 방지


def _peak_rms(wav: Path) -> tuple[float, float]:
    """16비트 PCM wav 의 피크/RMS 진폭(0~1)을 계산."""
    try:
        raw = wav.read_bytes()[44:]  # 44바이트 wav 헤더 제외
    except OSError:
        return 0.0, 0.0
    raw = raw[: len(raw) - (len(raw) % 2)]
    if not raw:
        return 0.0, 0.0
    a = array.array("h")
    a.frombytes(raw)
    if not a:
        return 0.0, 0.0
    peak = max(abs(x) for x in a) / 32768.0
    rms = (sum(x * x for x in a) / len(a)) ** 0.5 / 32768.0
    return peak, rms


def _looks_hallucinated(text: str) -> bool:
    """무음 구간에서 Whisper 가 만드는 반복 환각인지 판정."""
    words = text.split()
    n = len(words)
    if n == 0:
        return False
    # 같은 단어가 총 10회 이상 등장 (연속이 아니어도) → 환각 (nosotros…, téma…)
    if Counter(words).most_common(1)[0][1] >= 10:
        return True
    if n >= 6 and len(set(words)) <= max(2, n // 8):
        return True  # 거의 같은 단어만 반복
    run = 1
    for i in range(1, n):
        run = run + 1 if words[i] == words[i - 1] else 1
        if run >= 5:
            return True  # 동일 단어 5회 연속
    # 공백 없는 긴 반복 문자열 (HaleHale…, wwww… 류): 문자 다양성이 매우 낮음
    if len(text) >= 24 and len(set(text)) <= len(text) * 0.25:
        return True
    return False

_mlx_lock = threading.Lock()          # 부분 전사 동시 실행 방지
_state: dict[str, dict] = {}          # jid → {"processed", "lines", "busy", "error"}


def _st(jid: str) -> dict:
    return _state.setdefault(
        jid, {"processed": 0.0, "lines": [], "busy": False,
              "error": None, "done": False})


def get_state(jid: str) -> dict:
    s = _state.get(jid)
    if not s:
        return {"processed": 0.0, "lines": [], "busy": False,
                "error": None, "done": False}
    return {k: s.get(k) for k in ("processed", "lines", "busy", "error", "done")}


def append_chunk(jid: str, data: bytes):
    with open(manager.job_dir(jid) / "recording.webm", "ab") as f:
        f.write(data)


# 모든 부분 전사를 단일 영속 스레드에서 처리한다.
# 이유: Qwen3-ASR(MLX)의 GPU 스트림은 세션을 만든 스레드에 묶여 있어,
# 청크마다 새 스레드를 띄우면 "There is no Stream(gpu, N)" 에러가 난다.
# 한 스레드로 고정하면 세션·스트림이 일관되게 유지된다. (whisper 도 그대로 동작)
_task_q: "queue.Queue" = queue.Queue()
_worker_started = False
_worker_lock = threading.Lock()


def _worker_loop():
    while True:
        fn = _task_q.get()
        try:
            fn()
        except Exception:
            pass
        finally:
            _task_q.task_done()


def _ensure_worker():
    global _worker_started
    if not _worker_started:
        with _worker_lock:
            if not _worker_started:
                threading.Thread(target=_worker_loop, daemon=True).start()
                _worker_started = True


def schedule_file_stream(jid: str, opts: dict):
    """업로드된 파일을 윈도우 단위로 전사해 live 상태로 스트리밍 (단일 워커)."""
    _ensure_worker()
    _task_q.put(lambda: _stream_file(jid, opts))


def schedule_transcribe(jid: str, opts: dict):
    st = _st(jid)
    if st["busy"]:
        return  # 다음 청크 때 밀린 구간까지 한꺼번에 처리
    st["busy"] = True
    _ensure_worker()
    _task_q.put(lambda: _work(jid, opts))


_TRANSLATE_MODES = ("bilingual", "ko2en", "en2ko")


def _apply_translation(text: str, lang):
    """language 모드에 따라 번역 적용. 반환: (표시텍스트, 줄바꿈여부)."""
    from . import stt
    if lang == "bilingual":
        return stt.translate_bilingual(text), True   # 한+영 병기 (2줄)
    if lang == "ko2en":  # 원문(입력) + 영어 번역(출력) 둘 다 표시
        return f"🗣 {text}\n🌐 {stt.translate_to(text, 'en')}", True
    if lang == "en2ko":  # 원문(입력) + 한국어 번역(출력) 둘 다 표시
        return f"🗣 {text}\n🌐 {stt.translate_to(text, 'ko')}", True
    return text, False


# ── 번역 전용 워커: 전사와 분리. 원문 먼저 표시 → 번역되면 해당 줄을 갱신 ──
_tr_q: "queue.Queue" = queue.Queue()
_tr_started = False
_tr_lock = threading.Lock()


def _tr_worker_loop():
    from . import stt
    stt.warmup_translation()  # translategemma 미리 로드 (첫 줄 지연 최소화)
    while True:
        jid, idx, ts, text, lang = _tr_q.get()
        try:
            translated, nl = _apply_translation(text, lang)
            st = _st(jid)
            if 0 <= idx < len(st["lines"]):
                st["lines"][idx] = (f"[{ts}]\n{translated}" if nl
                                    else f"[{ts}] {translated}")
        except Exception:
            pass
        finally:
            _tr_q.task_done()


def _ensure_tr_worker():
    global _tr_started
    if not _tr_started:
        with _tr_lock:
            if not _tr_started:
                threading.Thread(target=_tr_worker_loop, daemon=True).start()
                _tr_started = True


def _enqueue_tr(jid: str, idx: int, ts: str, text: str, lang: str):
    _ensure_tr_worker()
    _tr_q.put((jid, idx, ts, text, lang))


def _work(jid: str, opts: dict):
    st = _st(jid)
    try:
        d = manager.job_dir(jid)
        rec = d / "recording.webm"
        if not rec.exists():
            return
        start = st["processed"]
        tail = d / "live-tail.wav"
        # processed 이후 구간을 16kHz mono wav로 추출. 단, 한 번에 처리하는 길이를
        # MAX_TAIL 로 제한한다(메모리 폭증/크래시 방지). -ss 를 -i 앞에 둬 빠른 seek.
        r = subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{start:.2f}", "-i", str(rec),
             "-t", f"{MAX_TAIL:.2f}",
             "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(tail)],
            capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg: {r.stderr[-300:]}")
        tail_dur = max(0.0, (tail.stat().st_size - 44) / 32000.0)  # 16k*2byte
        if tail_dur < 1.0:
            return
        # 무음 구간은 전사하지 않는다 (Whisper 가 무음에서 반복 환각을 낸다)
        peak, _rms = _peak_rms(tail)
        if peak < SILENCE_PEAK:
            st["processed"] = start + tail_dur
            st["error"] = None
            return
        from . import stt
        with _mlx_lock:  # GPU 동시 사용 방지 (whisper/qwen 공통)
            res = stt.transcribe(
                tail,
                model=opts.get("whisper_model"),
                language=opts.get("language") or "ko",
                initial_prompt=opts.get("terms"),
            )
        text = (res.get("text") or "").strip()
        if text and not _looks_hallucinated(text):  # 환각 패턴은 버림
            m, s = divmod(int(start), 60)
            ts = f"{m}:{s:02d}"
            st["lines"].append(f"[{ts}] {text}")  # 원문 즉시 표시
            lang = opts.get("language")
            if lang in _TRANSLATE_MODES:           # 번역은 비동기로 해당 줄 갱신
                _enqueue_tr(jid, len(st["lines"]) - 1, ts, text, lang)
        st["processed"] = start + tail_dur
        st["error"] = None
    except Exception as e:
        st["error"] = str(e)[:300]
    finally:
        st["busy"] = False


_PREVIEW_WINDOW = 20.0  # 업로드 미리보기 전사 윈도우(초)


def _stream_file(jid: str, opts: dict):
    """업로드된 input.* 파일을 윈도우 단위로 전사해 live 상태로 흘려보낸다."""
    from . import stt
    d = manager.job_dir(jid)
    st = _st(jid)
    st["lines"] = []
    st["processed"] = 0.0
    st["error"] = None
    st["done"] = False
    srcs = sorted(d.glob("input.*"))
    if not srcs:
        st["error"] = "입력 파일이 없습니다"
        st["done"] = True
        return
    src, full, seg = srcs[0], d / "_preview.wav", d / "_preview_seg.wav"
    try:
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", str(src), "-ar", "16000", "-ac", "1",
             "-c:a", "pcm_s16le", str(full)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg: {r.stderr[-200:]}")
        total = max(0.0, (full.stat().st_size - 44) / 32000.0)
        pos = 0.0
        while pos < total:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(full), "-ss", f"{pos:.2f}",
                 "-t", f"{_PREVIEW_WINDOW:.2f}", "-ar", "16000", "-ac", "1",
                 "-c:a", "pcm_s16le", str(seg)], capture_output=True)
            if seg.exists() and (seg.stat().st_size - 44) > 32000:  # >1초
                peak, _r = _peak_rms(seg)
                if peak >= SILENCE_PEAK:  # 무음 윈도우는 건너뜀
                    res = stt.transcribe(
                        seg, model=opts.get("whisper_model"),
                        language=opts.get("language") or "ko",
                        initial_prompt=opts.get("terms"))
                    text = (res.get("text") or "").strip()
                    if text and not _looks_hallucinated(text):
                        m, s = divmod(int(pos), 60)
                        ts = f"{m}:{s:02d}"
                        st["lines"].append(f"[{ts}] {text}")  # 원문 즉시
                        lang = opts.get("language")
                        if lang in _TRANSLATE_MODES:          # 번역 비동기 갱신
                            _enqueue_tr(jid, len(st["lines"]) - 1, ts, text, lang)
            pos += _PREVIEW_WINDOW
            st["processed"] = min(pos, total)
        seg.unlink(missing_ok=True)
    except Exception as e:
        st["error"] = str(e)[:200]
    finally:
        full.unlink(missing_ok=True)
        st["done"] = True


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
