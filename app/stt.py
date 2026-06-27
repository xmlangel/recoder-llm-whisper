"""STT 엔진 추상화 — mlx-whisper / Qwen3-ASR 선택 지원.

모델 식별 규칙:
- "qwen3-asr-0.6b" / "qwen3-asr-1.7b" → Qwen3-ASR (한·중·일 특화, mlx-qwen3-asr)
- 그 외 (mlx-community/whisper-*) → mlx-whisper

두 엔진 모두 동일한 형태를 반환한다:
    {"text": str, "segments": [{"start": float, "end": float, "text": str}, ...]}
이로써 화자분리 병합(step_merge)은 엔진과 무관하게 동작한다.
"""
from __future__ import annotations

import threading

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


def _whisper_lang(language):
    # auto/bilingual 은 언어 자동 감지로 전사
    return None if language in ("auto", "bilingual") else (language or "ko")


# ── 한↔영 번역 (작은 LLM, 병기 출력) ───────────────────────────
TRANS_MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
_trans = {"model": None, "tok": None}
_trans_lock = threading.Lock()


def translate_bilingual(text: str) -> str:
    """한 줄을 '한국어: ...\\n영어: ...' 병기로 변환. 실패 시 원문 반환."""
    text = (text or "").strip()
    if not text:
        return ""
    try:
        with _trans_lock:
            if _trans["model"] is None:
                from mlx_lm import load
                _trans["model"], _trans["tok"] = load(TRANS_MODEL)
            from mlx_lm import generate
            tok = _trans["tok"]
            prompt = (
                "다음 문장을 한국어와 영어로 번역해 아래 형식으로만 출력해. "
                "한국어는 순수 한국어로만 쓰고 한자나 중국어를 절대 쓰지 마. "
                "다른 설명은 쓰지 마.\n"
                "한국어: <한국어 번역>\n영어: <English translation>\n\n"
                "문장: " + text)
            p = tok.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True)
            out = generate(_trans["model"], tok, prompt=p,
                           max_tokens=200, verbose=False)
        return out.strip() or text
    except Exception:
        return text  # 번역 실패해도 원문은 보존


def transcribe(audio_path, *, model=None, language="ko",
               initial_prompt=None, word_timestamps=False) -> dict:
    """엔진 무관 전사.

    반환: {"text": str, "segments": [{"start","end","text"}, ...]}
    (mlx-whisper 의 경우 word 정보 등 추가 필드가 더 포함될 수 있다 — 호환됨)
    """
    if is_qwen(model):
        repo = QWEN_REPOS.get(str(model).lower(), QWEN_REPOS["qwen3-asr-0.6b"])
        lang = None if language in (None, "auto", "bilingual") else _QWEN_LANG.get(language, "Korean")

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
