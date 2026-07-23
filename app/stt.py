"""STT 엔진 추상화 — mlx-whisper / Qwen3-ASR 선택 지원.

모델 식별 규칙:
- "qwen3-asr-0.6b" / "qwen3-asr-1.7b" → Qwen3-ASR (한·중·일 특화, mlx-qwen3-asr)
- 그 외 (mlx-community/whisper-*) → mlx-whisper

두 엔진 모두 동일한 형태를 반환한다:
    {"text": str, "segments": [{"start": float, "end": float, "text": str}, ...]}
이로써 화자분리 병합(step_merge)은 엔진과 무관하게 동작한다.
"""
from __future__ import annotations

import json
import re
import threading
import urllib.request

# 드롭다운 값 → 실제 HuggingFace 리포
QWEN_REPOS = {
    "qwen3-asr-0.6b": "Qwen/Qwen3-ASR-0.6B",
    "qwen3-asr-1.7b": "Qwen/Qwen3-ASR-1.7B",
}
# 언어 코드 → Qwen3-ASR 언어명
_QWEN_LANG = {"ko": "Korean", "en": "English"}

_qwen_sessions: dict[str, object] = {}     # repo → Session (모델 캐시, 재로드 방지)
_qwen_load_lock = threading.Lock()


def is_qwen(model: str | None) -> bool:
    return bool(model) and str(model).lower().startswith("qwen3-asr")


def _qwen_session(repo: str):
    s = _qwen_sessions.get(repo)
    if s is None:
        with _qwen_load_lock:
            s = _qwen_sessions.get(repo)
            if s is None:
                from mlx_qwen3_asr import Session
                s = Session(model=repo)
                _qwen_sessions[repo] = s
    return s


# 자동 감지가 필요한 모드: 진짜 자동 + 양방향 병기(원문 언어 미정)만.
# 방향 모드(ko2en·en2ko)는 소스 언어가 정해져 있으므로 자동 감지로 두면 안 된다 —
# 짧은 창에서 auto-detect가 오판해 한국어를 로마자로 오전사("Månd deung hanbom")한다.
_AUTO_MODES = ("auto", "bilingual")
_MODE_SRC_LANG = {"ko2en": "ko", "en2ko": "en"}   # 방향 모드 → 소스(전사) 언어 고정
# 라이브 번역 UI 모드(오프라인 파이프라인엔 번역 의미 없음 — 정규화 대상)
_TRANSLATE_UI_MODES = ("bilingual", "ko2en", "en2ko")


def _whisper_lang(language):
    if language in _MODE_SRC_LANG:      # 방향 모드: 소스 언어를 whisper 에 지정
        return _MODE_SRC_LANG[language]
    return None if language in _AUTO_MODES else (language or "ko")


# ── 한↔영 번역 (Ollama translategemma — 전용 모델, 빠름) ────────────
TRANS_MODEL = "translategemma:latest"
OLLAMA_URL = "http://localhost:11434/api/generate"
_CJK = re.compile(r"[一-鿿㐀-䶿]")  # 한국어 줄에 섞이는 중국어 한자 제거용


def is_korean(text: str) -> bool:
    return bool(re.search(r"[가-힣]", text or ""))


def _src_lang(text: str) -> str:
    return "Korean" if is_korean(text) else "English"


def _ollama_translate(text: str, src: str, tgt: str) -> str:
    # "translation engine, return only the translation" → 옵션·설명 없이 단일 번역
    data = json.dumps({
        "model": TRANS_MODEL,
        "prompt": (f"You are a translation engine. Return only the {tgt} translation "
                   f"of the input, nothing else. No options, no explanation.\n"
                   f"Input: {text}"),
        "stream": False,
        "options": {"temperature": 0},
        "keep_alive": "30m",  # 모델을 메모리에 유지(첫 호출 후 빠름)
    }).encode()
    req = urllib.request.Request(
        OLLAMA_URL, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read()).get("response", "").strip()


def _ollama_translate_stream(text: str, tgt: str, on_delta) -> str:
    """Ollama 스트리밍 번역: 토큰이 오는 대로 on_delta(누적문자열) 호출, 최종 반환."""
    data = json.dumps({
        "model": TRANS_MODEL,
        "prompt": (f"You are a translation engine. Return only the {tgt} translation "
                   f"of the input, nothing else. No options, no explanation.\n"
                   f"Input: {text}"),
        "stream": True,
        "options": {"temperature": 0},
        "keep_alive": "30m",
    }).encode()
    req = urllib.request.Request(
        OLLAMA_URL, data=data, headers={"Content-Type": "application/json"})
    acc = []
    with urllib.request.urlopen(req, timeout=60) as r:
        for raw in r:                       # NDJSON: 한 줄에 하나의 JSON
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except ValueError:
                continue
            piece = obj.get("response", "")
            if piece:
                acc.append(piece)
                try:
                    on_delta("".join(acc).strip())
                except Exception:
                    pass
            if obj.get("done"):
                break
    return "".join(acc).strip()


def translate_to_stream(text: str, target: str, on_delta) -> str:
    """문장을 target('ko'|'en')으로 스트리밍 번역(로컬 Ollama). 실패/동일언어면 원문."""
    text = (text or "").strip()
    if not text:
        return ""
    tgt = "Korean" if target == "ko" else "English"
    if _src_lang(text) == tgt:
        return text
    try:
        out = _ollama_translate_stream(text, tgt, on_delta)
        if target == "ko":
            out = _CJK.sub("", out)
        return out or text
    except Exception:
        # 스트리밍 실패 시 비스트리밍 1회 폴백
        return translate_to(text, target)


def translate_to(text: str, target: str) -> str:
    """문장을 target('ko'|'en') 한 언어로만 번역. 실패/동일언어면 원문 반환."""
    text = (text or "").strip()
    if not text:
        return ""
    tgt = "Korean" if target == "ko" else "English"
    src = _src_lang(text)
    if src == tgt:
        return text  # 이미 목표 언어
    try:
        out = _ollama_translate(text, src, tgt)
        if target == "ko":
            out = _CJK.sub("", out)
        return out or text
    except Exception:
        return text


def translate_bilingual(text: str) -> str:
    """'한국어: ...\\n영어: ...' 병기. 원문 언어를 감지해 반대편만 번역."""
    text = (text or "").strip()
    if not text:
        return ""
    if _src_lang(text) == "Korean":
        ko, en = text, translate_to(text, "en")
    else:
        en, ko = text, translate_to(text, "ko")
    return f"한국어: {ko}\n영어: {en}"


def warmup_translation():
    """translategemma 를 미리 로드(첫 줄 지연 방지). 실패 무시."""
    try:
        _ollama_translate("안녕하세요", "Korean", "English")
    except Exception:
        pass


def transcribe(audio_path, *, model=None, language="ko",
               initial_prompt=None, word_timestamps=False) -> dict:
    """엔진 무관 전사.

    반환: {"text": str, "segments": [{"start","end","text"}, ...]}
    (mlx-whisper 의 경우 word 정보 등 추가 필드가 더 포함될 수 있다 — 호환됨)
    """
    if is_qwen(model):
        repo = QWEN_REPOS.get(str(model).lower(), QWEN_REPOS["qwen3-asr-0.6b"])
        # 방향 모드는 소스 언어 고정(ko2en→Korean, en2ko→English), auto/bilingual만 감지.
        # 매핑에 없는 언어는 강제 Korean 대신 자동감지(None) — whisper 경로와 일관.
        wl = _MODE_SRC_LANG.get(language, language)
        lang = None if (wl is None or wl in _AUTO_MODES) else _QWEN_LANG.get(wl)

        def _run():
            return _qwen_session(repo).transcribe(
                str(audio_path),
                language=lang,
                context=initial_prompt or "",  # 용어 바이어싱
                return_timestamps=True,
            )
        try:
            res = _run()
        except Exception:
            # MLX 스트림/스레드 문제 등 → 세션 폐기 후 1회 재시도
            _qwen_sessions.pop(repo, None)
            res = _run()
        segs = []
        for s in (getattr(res, "segments", None) or []):
            get = s.get if isinstance(s, dict) else (lambda k, d=None: getattr(s, k, d))
            segs.append({
                "start": float(get("start", 0.0) or 0.0),
                "end": float(get("end", 0.0) or 0.0),
                "text": (get("text", "") or ""),
            })
        text = (getattr(res, "text", "") or "")
        if not segs and text:  # 타임스탬프가 없으면 통짜 세그먼트로 대체
            segs = [{"start": 0.0, "end": 0.0, "text": text}]
        return {"text": text, "segments": segs}

    # ── 기본: mlx-whisper ──
    import mlx_whisper
    return mlx_whisper.transcribe(
        str(audio_path),
        path_or_hf_repo=model or "mlx-community/whisper-large-v3-turbo",
        language=_whisper_lang(language),
        word_timestamps=word_timestamps,
        initial_prompt=initial_prompt or None,
        condition_on_previous_text=False,   # 무음 구간 반복 환각 전파 차단
        no_speech_threshold=0.6,
        logprob_threshold=-1.0,
        compression_ratio_threshold=2.4,
        temperature=0.0,
        verbose=False,
    )
