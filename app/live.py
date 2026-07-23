"""실시간 녹음: 브라우저 webm 청크 수신 + 30초 단위 부분 전사.

부분 전사는 임시 자막용(화자 분리 없음). 녹음 종료 시 recording.webm → input.webm으로
넘겨 정식 파이프라인이 최종 회의록을 생성한다.
"""
from __future__ import annotations

import json
import queue
import subprocess
import threading
from collections import Counter, OrderedDict
from pathlib import Path

from .jobs import manager

SILENCE_PEAK = 0.02  # 이 피크 진폭(0~1) 미만이면 무음으로 보고 전사 생략
MAX_TAIL = 30.0      # 부분 전사 1회당 최대 처리 길이(초). 재시작 후 누적분 한방 전사 방지


def _read_wav_raw(wav: Path):
    """16비트 PCM wav 의 원시 샘플 바이트(헤더 44B 제외)를 반환. 비거나 실패면 None."""
    try:
        raw = wav.read_bytes()[44:]
    except OSError:
        return None
    raw = raw[: len(raw) - (len(raw) % 2)]
    return raw or None


def _write_wav_raw(path: Path, raw: bytes, sr: int = 16000):
    """원시 PCM 바이트를 올바른 헤더의 16-bit mono wav로 기록(트림된 tail 재저장용)."""
    import struct
    with open(path, "wb") as f:
        f.write(b"RIFF"); f.write(struct.pack("<I", 36 + len(raw))); f.write(b"WAVE")
        f.write(b"fmt "); f.write(struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16))
        f.write(b"data"); f.write(struct.pack("<I", len(raw))); f.write(raw)


def _peak_of(raw: bytes) -> float:
    """int16 PCM 바이트의 피크 진폭(0~1). 핫패스 — numpy 있으면 벡터, 없으면 audioop 폴백.
    프로덕션 .venv 는 numpy(torch 경유)로 빠르게, 경량 .venv-qa 는 audioop(stdlib)로 의존성 0.
    (audioop 는 3.13 제거 예정 — 그때는 numpy 경로만 남음.)"""
    if not raw:
        return 0.0
    try:
        import numpy as np
        return float(np.abs(np.frombuffer(raw, np.int16)).max()) / 32768.0
    except ImportError:
        import audioop
        return audioop.max(raw, 2) / 32768.0


def _rms_of(raw: bytes) -> float:
    """int16 PCM 바이트의 RMS 진폭(0~1). numpy 우선, audioop 폴백."""
    if not raw:
        return 0.0
    try:
        import numpy as np
        a = np.frombuffer(raw, np.int16).astype(np.float32)
        return float(np.sqrt(np.mean(a * a))) / 32768.0
    except ImportError:
        import audioop
        return audioop.rms(raw, 2) / 32768.0


def _peak_rms(wav: Path) -> tuple[float, float]:
    """16비트 PCM wav 의 피크/RMS 진폭(0~1)."""
    raw = _read_wav_raw(wav)
    if not raw:
        return 0.0, 0.0
    return _peak_of(raw), _rms_of(raw)


def _safe_cut(raw: bytes, sr: int = 16000, frame: float = 0.05,
              thresh: float = SILENCE_PEAK, min_keep: float = 1.0,
              max_defer: float = 3.0):
    """윈도우 끝이 발화 도중이면 마지막 무음 지점까지만 처리하도록 컷 지점(초)을 찾는다.

    라이브 전사는 오디오를 윈도우로 잘라 각각 독립 전사하는데, 경계에 걸친 단어는
    반토막 나서 whisper 가 버린다(1~2단어 유실). 끝이 발화 중이면 마지막 무음 경계까지만
    전사하고 나머지(진행 중 단어)는 다음 회차로 넘겨 경계 절단을 없앤다.
    반환: (cut_sec, trimmed). 끝이 이미 무음이거나 max_defer 내 무음이 없으면 (전체, False).
    프레임 peak 는 _peak_of(numpy/audioop 폴백)로 계산(핫패스).
    """
    n = len(raw) // 2                       # 샘플 수 (16-bit → 2바이트)
    total = n / sr
    if total <= min_keep:
        return total, False
    fs = max(1, int(frame * sr))

    def pk(i0, i1):                          # 샘플 인덱스 → 바이트 슬라이스 peak
        return _peak_of(raw[max(0, i0) * 2: i1 * 2])

    if pk(n - fs, n) < thresh:              # 끝이 무음 → 단어 경계, 전체 전진
        return total, False
    limit = max(int(min_keep * sr), n - int(max_defer * sr))
    i = n - fs
    while i > limit:                        # 뒤에서부터 마지막 무음 프레임 탐색
        if pk(i - fs, i) < thresh:
            return i / sr, True             # 여기까지만 전사, 이후는 다음 회차로
        i -= fs
    return total, False                     # max_defer 내 무음 없음(연속 발화) → 전체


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

_STATE_KEYS = ("processed", "lines", "busy", "error", "done", "seq")


def _new_state() -> dict:
    return {"processed": 0.0, "lines": [], "busy": False,
            "error": None, "done": False, "seq": 0}


class _LiveRegistry:
    """라이브 세션 상태(state)·SSE Event·종료 tombstone 을 단일 락으로 캡슐화(P1-13).

    이전에는 _state/_events/_finalized 3개 모듈-전역을 3주체(전사·번역 워커, SSE 제너레이터)가
    락 없이 만지고, 생성·종료 정합을 흩어진 코드로 수동 유지했다. 여기서 한 락 + 명시적 생명주기
    메서드(get/event/bump/finalize_mark/cleanup/snapshot)로 모은다. tombstone 은 상한을 둬 reap.

    SSE Event.set() 은 락 밖에서 호출한다(대기 제너레이터가 락을 기다리며 데드락하지 않게).
    """
    _TOMBSTONE_MAX = 256

    def __init__(self):
        self._lock = threading.RLock()
        self._state: dict[str, dict] = {}
        self._events: dict[str, threading.Event] = {}
        self._finalized: "OrderedDict[str, bool]" = OrderedDict()

    def get(self, jid: str, create: bool = False):
        with self._lock:
            s = self._state.get(jid)
            if s is None and create:
                s = _new_state()
                self._state[jid] = s
            return s

    def event(self, jid: str) -> threading.Event:
        with self._lock:
            ev = self._events.get(jid)
            if ev is None:
                ev = threading.Event()
                self._events[jid] = ev
            return ev

    def bump(self, jid: str):
        """seq 증가 + Event 세팅. 상태 없는(종료된) 잡은 되살리지 않음(Event 생성 안 함)."""
        with self._lock:
            s = self._state.get(jid)
            if s is None:
                return
            s["seq"] = s.get("seq", 0) + 1
            ev = self._events.get(jid)      # get: 없으면 안 만듦(죽은 잡 부활 방지)
        if ev is not None:
            ev.set()

    def is_finalized(self, jid: str) -> bool:
        with self._lock:
            return jid in self._finalized

    def snapshot(self, jid: str) -> dict:
        with self._lock:
            s = self._state.get(jid)
            if not s:
                return _new_state()
            return {k: s.get(k) for k in _STATE_KEYS}

    def finalize_mark(self, jid: str):
        """종료: finalized 등록(상한 reap) + 상태 제거 + Event set&제거(대기 스트림 깨움)."""
        with self._lock:
            self._finalized[jid] = True
            while len(self._finalized) > self._TOMBSTONE_MAX:
                self._finalized.popitem(last=False)   # 가장 오래된 tombstone reap
            self._state.pop(jid, None)
            ev = self._events.pop(jid, None)
        if ev is not None:
            ev.set()

    def cleanup(self, jid: str):
        """작업 삭제(DELETE): 상태·Event·tombstone 회수. 대기 스트림은 깨워 종료시킴."""
        with self._lock:
            self._state.pop(jid, None)
            ev = self._events.pop(jid, None)
            self._finalized.pop(jid, None)
        if ev is not None:
            ev.set()


_reg = _LiveRegistry()


# 기존 시그니처를 유지하는 얇은 위임 헬퍼(호출부 변경 최소화).
def _event(jid: str) -> threading.Event:
    return _reg.event(jid)


def _bump(jid: str):
    _reg.bump(jid)


def cleanup(jid: str):
    """작업 삭제 시 SSE 관련 자료구조를 회수(누수 방지). main 의 delete 에서 호출."""
    _reg.cleanup(jid)


def _st(jid: str) -> dict:
    return _reg.get(jid, create=True)


def get_state(jid: str) -> dict:
    return _reg.snapshot(jid)


def stream_events(jid: str, heartbeat: float = 15.0):
    """SSE 생성기: 상태가 바뀔 때마다 즉시 현재 상태를 밀어낸다.

    상태 수명 3구간을 구분한다:
    - 아직 시작 전(_state 없음, finalize 안 됨): 상태가 생길 때까지 대기(짧은 폴링).
      녹음 시작 직후 첫 청크 전이라도 SSE 를 닫지 않는다(닫으면 자막이 영영 안 옴).
    - 진행 중(_state 있음): seq 변경 시 즉시 push, 없으면 heartbeat.
    - 종료(finalize 로 _state 제거 + _finalized 등록): done 이벤트 후 종료.

    Event 를 읽기 전에 clear 하여 lost-wakeup(읽는 사이 들어온 bump 유실)을 막는다.
    """
    ev = _event(jid)
    last_seq = -1
    seen = False                           # 이 스트림이 상태를 한 번이라도 본 적 있나
    while True:
        ev.clear()                         # 먼저 clear → 이후 bump 는 wait 를 즉시 깨움
        st = _reg.get(jid)
        if st is None:
            # 종료(finalize) 또는 삭제(cleanup) 로 상태가 사라짐. 시작 전(아직 못 봄)이
            # 아니라면 done 을 보내 종료한다(cleanup 후 무한 heartbeat 방지).
            if _reg.is_finalized(jid) or seen:
                yield "event: done\ndata: {}\n\n"
                return
            ev.wait(timeout=2.0)           # 아직 시작 전 — 상태가 생기길 대기
            yield ":hb\n\n"
            continue
        seen = True
        seq = st.get("seq", 0)
        if seq != last_seq:                # 변경분 push
            last_seq = seq
            yield "data: " + json.dumps(get_state(jid), ensure_ascii=False) + "\n\n"
            continue                       # 곧바로 재점검(연속 업데이트 대비)
        ev.wait(timeout=heartbeat)         # 변경 없음 — 다음 bump 또는 heartbeat 까지
        yield ":hb\n\n"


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
    import logging
    while True:
        fn = _task_q.get()
        try:
            fn()
        except Exception:
            logging.getLogger("live").exception("live worker task failed")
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
    if _reg.is_finalized(jid):      # 이미 종료된 잡이면 되살리지 않음
        return
    st = _st(jid)
    if st["busy"]:
        return  # 다음 청크 때 밀린 구간까지 한꺼번에 처리
    st["busy"] = True
    _bump(jid)          # '전사 중' 표시 즉시 반영
    _ensure_worker()
    _task_q.put(lambda: _work(jid, opts))


_TRANSLATE_MODES = ("bilingual", "ko2en", "en2ko")

# ── 라이브 줄은 구조화 레코드(dict)로 보관한다(P1-6). 사전 포맷 문자열이 아니라
#    {ts, text} 또는 {ts, src, tgt} 로 들어 있어 프런트가 정규식 되파싱 없이 렌더하고,
#    타임스탬프 토글·원문/번역 독립 접근이 자연스럽다. tgt is None = 번역 대기.
#    표시 문자열 조립은 프런트(fmtLine)와 아래 _line_to_text(저장용) 두 곳에서만.


def _plain_line(ts: str, text: str) -> dict:
    return {"ts": ts, "text": text}


def _tr_line(ts: str, src: str, tgt: str | None) -> dict:
    return {"ts": ts, "src": src, "tgt": tgt}


def _line_to_text(line: dict, show_ts: bool = True) -> str:
    """구조화 줄 → 저장/평문용 문자열(live.txt)."""
    ts = f"[{line['ts']}]" if (show_ts and line.get("ts")) else ""
    if "src" in line:                        # 번역 줄
        tgt = line.get("tgt")
        tgt = "…" if tgt is None else tgt
        head = (ts + "\n") if ts else ""
        return f"{head}🗣 {line['src']}\n🌐 {tgt}"
    body = line.get("text", "")
    return f"{ts} {body}".strip() if ts else body


# ── 번역 전용 워커: 전사와 분리. 원문 먼저 표시 → 번역 토큰을 점진 갱신 ──
# 원문 줄은 _work 에서 이미 추가·push 되었고, 여기서는 그 줄을 번역이 오는 대로
# 갱신하며 _bump 로 SSE 를 깨운다. 짧은 간격의 토큰 폭주는 시간 기반으로 throttle.
_tr_q: "queue.Queue" = queue.Queue()
_tr_started = False
_tr_lock = threading.Lock()
_TR_PUSH_INTERVAL = 0.15   # 번역 토큰 SSE push 최소 간격(초) — 화면 과다 갱신 방지


def _set_tgt(jid: str, idx: int, tgt: str, push: bool):
    """번역 줄의 tgt 만 갱신(구조화 레코드)."""
    st = _reg.get(jid)
    if not st or not (0 <= idx < len(st["lines"])):
        return
    line = st["lines"][idx]
    if "src" not in line:
        return
    line["tgt"] = tgt
    if push:
        _bump(jid)


def _stream_line(jid: str, idx: int, ts: str, src: str, tgt: str):
    """번역 줄의 tgt 를 토큰이 오는 대로 갱신한다(로컬 Ollama)."""
    from . import stt
    import time as _t
    last = {"t": 0.0}

    def on_delta(partial: str):
        now = _t.monotonic()
        if now - last["t"] >= _TR_PUSH_INTERVAL:
            last["t"] = now
            _set_tgt(jid, idx, partial, True)

    final = (stt.translate_to_stream(src, tgt, on_delta) or "").strip()
    if not final or final == src.strip():   # 번역 실패/무변화 → 원문 박제 방지
        final = "(번역 실패)"
    _set_tgt(jid, idx, final, True)


def _tr_worker_loop():
    from . import stt
    stt.warmup_translation()  # translategemma 미리 로드 (첫 줄 지연 최소화)
    while True:
        jid, idx, ts, text, lang = _tr_q.get()
        try:
            # bilingual: 원문 언어 감지해 반대편으로. ko2en/en2ko: 지정 방향.
            tgt = "en" if lang == "ko2en" else (
                "ko" if lang == "en2ko" else (
                    "en" if stt.is_korean(text) else "ko"))
            _stream_line(jid, idx, ts, text, tgt)
        except Exception:
            import logging
            logging.getLogger("live").exception("translation worker failed")
        finally:
            _tr_q.task_done()


def _ensure_tr_worker():
    global _tr_started
    if not _tr_started:
        with _tr_lock:
            if not _tr_started:
                threading.Thread(target=_tr_worker_loop, daemon=True).start()
                _tr_started = True


_TR_QUEUE_MAX = 16     # 번역 큐 상한: Ollama 가 전사보다 느릴 때 무한 성장 방지


def _enqueue_tr(jid: str, idx: int, ts: str, text: str, lang: str):
    _ensure_tr_worker()
    if _tr_q.qsize() >= _TR_QUEUE_MAX:
        return          # 너무 밀림 — 이 줄은 '🌐 …' 로 두고, 종료 시 finalize 가 채운다
    _tr_q.put((jid, idx, ts, text, lang))


def _work(jid: str, opts: dict):
    if _reg.is_finalized(jid):      # finalize 후 큐에 늦게 실행된 작업 → 무시(좀비 상태 방지)
        return
    st = _reg.get(jid)
    if st is None:
        return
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
        raw = _read_wav_raw(tail)
        if raw is None:
            return
        peak = _peak_of(raw)
        if peak < SILENCE_PEAK:
            st["processed"] = start + tail_dur
            st["error"] = None
            return
        # 경계 단어 유실 방지: 끝이 발화 도중이면 마지막 무음까지만 잘라 전사하고,
        # 진행 중인 단어는 다음 회차로 넘긴다. processed 도 그만큼만 전진.
        cut_sec, trimmed = _safe_cut(raw)
        if trimmed:
            _write_wav_raw(tail, raw[:int(cut_sec * 16000) * 2])  # 16-bit → 샘플당 2바이트
            advance = cut_sec
        else:
            advance = tail_dur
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
            lang = opts.get("language")
            if lang in _TRANSLATE_MODES:
                # 번역 모드: 원문을 먼저 '🗣 …\n🌐 …(번역 중)' 로 즉시 표시(push)하고
                # 번역 워커가 같은 줄을 토큰 단위로 갱신한다.
                st["lines"].append(_tr_line(ts, text, None))   # tgt=None = 번역 대기
                _bump(jid)                          # 원문 즉시 push
                _enqueue_tr(jid, len(st["lines"]) - 1, ts, text, lang)
            else:
                st["lines"].append(_plain_line(ts, text))  # 원문 즉시 표시
                _bump(jid)
        st["processed"] = start + advance     # 무음 컷 지점까지만 전진(경계 단어 보존)
        st["error"] = None
    except Exception as e:
        st["error"] = str(e)[:300]
        _bump(jid)
    finally:
        st["busy"] = False
        _bump(jid)                                  # busy 해제도 화면 반영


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
                        lang = opts.get("language")
                        if lang in _TRANSLATE_MODES:          # 번역 비동기 갱신
                            st["lines"].append(_tr_line(ts, text, None))
                            _bump(jid)
                            _enqueue_tr(jid, len(st["lines"]) - 1, ts, text, lang)
                        else:
                            st["lines"].append(_plain_line(ts, text))  # 원문 즉시
                            _bump(jid)
            pos += _PREVIEW_WINDOW
            st["processed"] = min(pos, total)
            _bump(jid)
        seg.unlink(missing_ok=True)
    except Exception as e:
        st["error"] = str(e)[:200]
    finally:
        full.unlink(missing_ok=True)
        st["done"] = True
        _bump(jid)                  # done=true 프레임 전달(프런트가 완료 감지·닫음)
        # SSE 자료구조 회수(상태 제거 + tombstone + Event set). 프런트는 data(st.done)
        # 또는 done 이벤트로 종료를 감지한다.
        _reg.finalize_mark(jid)


def _fill_pending_translations(lines: list[dict]) -> list[dict]:
    """저장 전, 번역 대기(tgt is None)로 남은 줄을 동기 번역으로 채운다(구조화 레코드).

    번역 실패(Ollama 다운)·무변화 시 translate_to 가 원문을 반환하므로, 결과가 원문과
    같으면 원문을 번역칸에 박제하지 않고 '(번역 실패)' 로 표시한다(X-1).
    """
    from . import stt
    out = []
    for ln in lines:
        if "src" not in ln or ln.get("tgt") is not None:
            out.append(ln)
            continue
        src = (ln.get("src") or "").strip()
        if not src:
            out.append({**ln, "tgt": ""})
            continue
        try:
            tgt = "en" if stt.is_korean(src) else "ko"
            trans = (stt.translate_to(src, tgt) or "").strip()
        except Exception:
            trans = ""
        if not trans or trans == src:
            trans = "(번역 실패)"
        out.append({**ln, "tgt": trans})
    return out


def finalize(jid: str) -> bool:
    """녹음 종료: recording.webm → input.webm, 라이브 자막 저장."""
    d = manager.job_dir(jid)
    rec = d / "recording.webm"
    if not rec.exists():
        return False
    try:
        rec.rename(d / "input.webm")
    except (FileNotFoundError, OSError):
        # 더블-stop 레이스: exists() 확인과 rename 사이에 다른 /stop 이 먼저 rename 함.
        # 500 대신 False → 호출부가 409(이미 처리됨)로 응답하게 한다(TOCTOU 방어).
        return False
    (d / "live-tail.wav").unlink(missing_ok=True)
    # 진행 중이던 마지막 전사가 있으면 잠깐 기다려 live.txt 에 반영(최대 ~3초).
    # 정식 transcript 는 input.webm 재전사라 무영향 — live.txt(다운로드 아티팩트) 보존용.
    st = _reg.get(jid)
    if st is not None and st.get("busy"):
        import time as _t
        for _ in range(30):
            if not st.get("busy"):
                break
            _t.sleep(0.1)
    if st and st["lines"]:
        # 아직 번역 안 끝난 줄(tgt=None)을 저장 전에 동기로 채운다. 안 그러면 마지막
        # 줄들이 플레이스홀더인 채 live.txt 에 박히고, 뒤늦게 온 번역은 상태가 이미
        # 사라져 조용히 유실된다(silent corruption). 남은 건 보통 1~2줄뿐.
        lines = _fill_pending_translations(st["lines"])
        (d / "live.txt").write_text(
            "\n".join(_line_to_text(l) for l in lines), encoding="utf-8")
    # 종료 표시: 상태 제거 + tombstone 등록 + Event set(대기 SSE 스트림이 done 후 종료).
    # 로컬 st 참조는 finalize_mark 가 레지스트리에서 pop 해도 위 저장까지 이미 사용 완료.
    _reg.finalize_mark(jid)
    return True
