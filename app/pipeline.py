"""회의록 파이프라인 단계 구현.

normalize → transcribe(mlx-whisper, GPU) → diarize(pyannote) → merge → summarize(mlx-lm, GPU)
모든 단계는 job 디렉터리에 산출물을 남기고, 재실행 시 산출물을 덮어쓴다.
"""
import json
import os
import subprocess
import threading
import time
from pathlib import Path

STEPS = ["normalize", "transcribe", "diarize", "merge", "summarize"]

STEP_LABELS = {
    "normalize": "오디오 정규화",
    "transcribe": "전사 (mlx-whisper)",
    "diarize": "화자 분리 (pyannote)",
    "merge": "병합",
    "summarize": "요약 (mlx-lm)",
}

DEFAULT_OPTIONS = {
    "whisper_model": "mlx-community/whisper-large-v3-turbo",
    "language": "ko",
    "num_speakers": None,
    "terms": ("Apache AGE, AgensGraph, AgensSQL, PostgreSQL, openCypher, "
              "pgvector, LDBC, Jira, Confluence, ONTOVIA, SKAI"),
    "diarization_model": "pyannote/speaker-diarization-community-1",
    "use_mps": True,   # 화자 분리 기본 GPU(MPS). 불안정하면 UI에서 해제 → CPU 폴백
    "llm_model": "mlx-community/Qwen3-8B-4bit",
    "max_tokens": 1500,
    "summary_prompt": (
        "아래는 한국어 회의 전사문입니다(SPEAKER_xx는 화자 라벨).\n"
        "다음 형식으로 정리해 주세요:\n"
        "1) 핵심 요약 (5줄 이내)\n"
        "2) 결정 사항\n"
        "3) 담당자별 액션 아이템\n"
        "4) 후속 논의 필요 항목\n\n"
        "--- 전사문 ---\n"
    ),
}


def _clear_mlx_cache(log):
    try:
        import mlx.core as mx
        mx.clear_cache()
        log("MLX 메모리 캐시 해제")
    except Exception:
        pass


def _require(path: Path, hint: str):
    if not path.exists():
        raise RuntimeError(f"{path.name} 없음 — 먼저 [{hint}] 단계를 실행하세요")


def _noop_progress(pct, note="", sub=None):
    """progress 콜백이 주어지지 않았을 때의 기본값(테스트·직접 호출용)."""


# pyannote diarization 의 대략적 내부 단계 순서(전체 진행률 추정용 분모).
# 실제 개수가 달라도 monotonic + 95% 캡이라 거짓 완료를 내지 않는다.
_DIARIZE_STEPS = ["segmentation", "speaker_counting", "embeddings", "discrete_diarization"]


def _diarize_hook(log, progress=None, every=25):
    """pyannote 내부 단계 진척을 job.log + progress 로 흘린다.

    pyannote 는 hook(step_name, artifact, total=, completed=) 을 배치마다 호출한다.
    - 로그(job.log): 단계 진입 시 한 번 + 단계 내부 every% 간격(폭주 방지).
    - 화면(progress): substep 을 가로지르는 **전체 진행률**(단조 증가, 95% 캡)과 함께
      하위 단계별 상태 리스트(sub=[{name,status,progress}])를 보고한다 → 화면에서 단계별 분리 표시.
    """
    progress = progress or _noop_progress
    # 대략적 순서로 미리 채워두고(대기), 진행하며 상태를 갱신한다. 예상 외 단계는 append.
    subs = [{"name": s, "status": "pending", "progress": 0} for s in _DIARIZE_STEPS]
    st = {"step": None, "last_log": -1, "max": 0}

    def _find(name):
        for x in subs:
            if x["name"] == name:
                return x
        x = {"name": name, "status": "pending", "progress": 0}
        subs.append(x)
        return x

    def hook(step_name, step_artifact, file=None, total=None, completed=None):
        cur = _find(step_name)
        if step_name != st["step"]:                  # 새 하위 단계 진입
            st["step"], st["last_log"] = step_name, -1
            reached = False                          # 이전 단계들은 done 으로 마감
            for x in subs:
                if x["name"] == step_name:
                    reached = True
                elif not reached and x["status"] != "done":
                    x.update(status="done", progress=100)
            cur["status"] = "running"
            log(f"  · {step_name}")

        frac = (completed / total) if (total and completed is not None) else 0.0
        cur["progress"] = int(frac * 100)
        idx = subs.index(cur)
        n = max(len(_DIARIZE_STEPS), len(subs))
        overall = max(st["max"], int(min(95, (idx + frac) / n * 100)))  # 단조 증가
        st["max"] = overall
        progress(overall, note=f"{step_name} {int(frac * 100)}%",
                 sub=[dict(x) for x in subs])

        if total and completed is not None:          # job.log 내부 % (throttle)
            pct = int(frac * 100)
            if pct >= st["last_log"] + every or completed >= total:
                st["last_log"] = pct
                log(f"    {step_name} {pct}%")

    return hook


def _extract_turns(dia):
    """pyannote 파이프라인 출력에서 화자 구간 리스트([{start,end,speaker}])를 뽑는다.

    pyannote 4.x 는 DiarizeOutput(speaker_diarization, exclusive_speaker_diarization, ...) 을,
    3.x 는 Annotation 을 직접 반환한다(itertracks 보유). 두 버전을 모두 지원한다.
    비중첩(exclusive) 분리가 전사 병합에 적합하다 — 한 시점에 한 화자.
    """
    if hasattr(dia, "itertracks"):          # pyannote 3.x (Annotation 직접 반환)
        annotation = dia
    else:                                   # pyannote 4.x (DiarizeOutput)
        annotation = (getattr(dia, "exclusive_speaker_diarization", None)
                      or dia.speaker_diarization)
    return [{"start": float(s.start), "end": float(s.end), "speaker": spk}
            for s, _, spk in annotation.itertracks(yield_label=True)]


def _start_progress_ticker(progress, est_seconds, note, interval=1.0):
    """경과 시간 기반으로 progress 를 추정해 올리는 데몬 스레드. stop 함수를 반환한다.

    네이티브 진행 콜백이 없는 단계(mlx-whisper 전사 등)용. 95%에서 멈춰 거짓 완료를 내지 않으며,
    실제 완료 시 호출부가 progress(100)으로 마무리한다. 추정이라 속도는 어림이지만 바가 '움직인다'.
    """
    stop = threading.Event()
    est = max(1.0, est_seconds)

    def run():
        t0 = time.time()
        while not stop.wait(interval):
            try:
                progress(min(95, int((time.time() - t0) / est * 100)), note=note)
            except Exception:
                return          # 중지(JobCancelled) 등 → ticker 조용히 종료(트레이스백 방지)

    threading.Thread(target=run, daemon=True).start()
    return stop.set


# ── 1. 정규화 ──────────────────────────────────────────────

def step_normalize(job_dir: Path, opts: dict, log, progress=_noop_progress):
    candidates = sorted(job_dir.glob("input.*"))
    if not candidates:
        raise RuntimeError("입력 오디오 파일이 없습니다")
    src = candidates[0]
    wav = job_dir / "audio.wav"
    cmd = ["ffmpeg", "-y", "-i", str(src),
           "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)]
    log("ffmpeg로 16kHz mono wav 변환 중...")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg 실패:\n{r.stderr[-2000:]}")
    log(f"정규화 완료 → audio.wav ({wav.stat().st_size / 1e6:.1f} MB)")


# ── 2. 전사 (mlx-whisper, GPU) ─────────────────────────

def step_transcribe(job_dir: Path, opts: dict, log, progress=_noop_progress):
    _require(job_dir / "audio.wav", "오디오 정규화")
    from . import stt

    model = opts.get("whisper_model") or DEFAULT_OPTIONS["whisper_model"]
    # 라이브 번역 모드(bilingual/ko2en/en2ko)가 UI 단일 언어 컨트롤을 통해 오프라인 업로드
    # 잡에도 실려 올 수 있다. 오프라인은 번역을 하지 않고 전체 파일을 한 번에 전사하므로,
    # 짧은 창 오판을 막으려던 방향-언어 고정(라이브 전용)이 오히려 잘못된 파일에 언어를
    # 강제할 수 있다. 오프라인에서는 번역 모드를 자동감지로 정규화한다.
    lang = opts.get("language") or "ko"
    if lang in stt._TRANSLATE_UI_MODES:
        lang = "auto"
    engine = "Qwen3-ASR" if stt.is_qwen(model) else "mlx-whisper"
    log(f"{engine} 전사 시작 (GPU, model={model})")
    log("※ 첫 실행은 모델 다운로드 때문에 오래 걸릴 수 있습니다")
    # mlx-whisper 는 진행 콜백이 없으므로 오디오 길이로 처리 시간을 추정해 바를 움직인다.
    # 16kHz·mono·16bit → 길이(초) = (바이트-44)/32000. turbo 모델 대략 ~15x 실시간 가정.
    wav = job_dir / "audio.wav"
    audio_sec = max(1.0, (wav.stat().st_size - 44) / 32000.0)
    t0 = time.time()
    stop = _start_progress_ticker(progress, est_seconds=audio_sec / 15.0, note="전사")
    try:
        res = stt.transcribe(
            wav,
            model=model,
            language=lang,
            initial_prompt=opts.get("terms"),
            word_timestamps=True,
        )
    finally:
        stop()
    progress(100, note="전사")
    # 무음 반복 환각 세그먼트 제거 (live 와 동일 기준: nosotros…, téma… 등)
    from .live import _looks_hallucinated
    segs = res.get("segments") or []
    kept = [s for s in segs if not _looks_hallucinated((s.get("text") or "").strip())]
    dropped = len(segs) - len(kept)
    res["segments"] = kept
    res["text"] = " ".join((s.get("text") or "").strip() for s in kept).strip()
    (job_dir / "whisper.json").write_text(
        json.dumps(res, ensure_ascii=False), encoding="utf-8")
    log(f"전사 완료: 세그먼트 {len(kept)}개"
        + (f" (환각 {dropped}개 제거)" if dropped else "")
        + f", {time.time() - t0:.0f}초")
    _clear_mlx_cache(log)


# ── 3. 화자 분리 (pyannote) ────────────────────────────────

def step_diarize(job_dir: Path, opts: dict, log, progress=_noop_progress):
    _require(job_dir / "audio.wav", "오디오 정규화")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN 환경변수가 없습니다. HuggingFace에서 pyannote 모델 약관 동의 후 "
            "read 토큰을 발급해 export HF_TOKEN=... 으로 설정하세요")
    from pyannote.audio import Pipeline

    model = opts.get("diarization_model") or DEFAULT_OPTIONS["diarization_model"]
    progress(0, note="모델 로드 중")   # 로드 구간은 콜백이 없어 라벨만 보인다(무한 바)
    log(f"pyannote 파이프라인 로드 중 ({model})...")
    try:
        pipeline = Pipeline.from_pretrained(model, token=token)
    except TypeError:
        pipeline = Pipeline.from_pretrained(model, use_auth_token=token)
    if pipeline is None:
        raise RuntimeError(
            "pyannote 모델을 받지 못했습니다. HF에서 해당 모델 약관 동의 여부와 토큰을 확인하세요")

    if opts.get("use_mps"):
        try:
            import torch
            pipeline.to(torch.device("mps"))
            log("MPS(GPU)에서 화자 분리 실행")
        except Exception as e:
            log(f"MPS 사용 실패 → CPU로 진행: {e}")

    kwargs = {}
    ns = opts.get("num_speakers")
    if ns:
        kwargs["num_speakers"] = int(ns)
    log("화자 분리 중... (길이에 비례해 시간이 걸립니다)")
    t0 = time.time()
    dia = pipeline(str(job_dir / "audio.wav"), hook=_diarize_hook(log, progress), **kwargs)
    turns = _extract_turns(dia)
    (job_dir / "diarization.json").write_text(
        json.dumps(turns, ensure_ascii=False), encoding="utf-8")
    speakers = sorted({t["speaker"] for t in turns})
    log(f"화자 분리 완료: 화자 {len(speakers)}명, 구간 {len(turns)}개, {time.time() - t0:.0f}초")


# ── 4. 병합 ────────────────────────────────────────────────

def step_merge(job_dir: Path, opts: dict, log, progress=_noop_progress):
    _require(job_dir / "whisper.json", "전사")
    _require(job_dir / "diarization.json", "화자 분리")
    res = json.loads((job_dir / "whisper.json").read_text(encoding="utf-8"))
    turns = json.loads((job_dir / "diarization.json").read_text(encoding="utf-8"))
    turn_list = [(t["start"], t["end"], t["speaker"]) for t in turns]

    def speaker_at(t):
        for s, e, spk in turn_list:
            if s <= t <= e:
                return spk
        if turn_list:
            return min(turn_list,
                       key=lambda x: min(abs(x[0] - t), abs(x[1] - t)))[2]
        return "SPEAKER_?"

    # 세그먼트 단위 다수결 화자 할당 (한국어 띄어쓰기 보존: seg["text"] 사용)
    rows = []
    for seg in res["segments"]:
        words = seg.get("words") or []
        if words:
            votes = {}
            for w in words:
                spk = speaker_at((w["start"] + w["end"]) / 2)
                votes[spk] = votes.get(spk, 0) + 1
            spk = max(votes, key=votes.get)
        else:
            spk = speaker_at((seg["start"] + seg["end"]) / 2)
        rows.append((spk, seg["start"], seg["end"], seg["text"].strip()))

    # 연속 동일 화자 합치기
    merged = []
    for spk, start, end, txt in rows:
        if merged and merged[-1]["speaker"] == spk:
            merged[-1]["text"] += " " + txt
            merged[-1]["end"] = end
        else:
            merged.append({"speaker": spk, "start": start, "end": end, "text": txt})

    (job_dir / "transcript.json").write_text(
        json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
    (job_dir / "transcript.txt").write_text(
        "\n".join(f"{m['speaker']}: {m['text']}" for m in merged), encoding="utf-8")
    log(f"병합 완료: 발화 {len(merged)}개 → transcript.txt / transcript.json")


# ── 5. 요약 (mlx-lm, GPU) ──────────────────────────────

def step_summarize(job_dir: Path, opts: dict, log, progress=_noop_progress):
    _require(job_dir / "transcript.txt", "병합")
    from mlx_lm import load, stream_generate

    model_name = opts.get("llm_model") or DEFAULT_OPTIONS["llm_model"]
    prompt_text = (opts.get("summary_prompt") or DEFAULT_OPTIONS["summary_prompt"])
    prompt_text += "\n" + (job_dir / "transcript.txt").read_text(encoding="utf-8")

    progress(0, note="모델 로드 중")   # 14B 로드는 길어서 라벨만 표시(무한 바)
    log(f"mlx-lm 모델 로드 중 (GPU, {model_name})")
    log("※ 첫 실행은 모델 다운로드 때문에 오래 걸릴 수 있습니다")
    model, tokenizer = load(model_name)
    prompt = prompt_text
    if getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "user", "content": prompt_text}]
        try:
            # Qwen3 등 추론 모델: thinking 모드 끄기 (요약에 <think> 섞이지 않게)
            prompt = tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True)
    max_tokens = int(opts.get("max_tokens") or 1500)
    t0 = time.time()
    log("요약 생성 중...")
    # 토큰을 스트리밍하며 생성 진척(생성 토큰 / max_tokens)을 화면에 반영한다.
    # EOS 로 일찍 끝나면 그 시점까지의 텍스트를 그대로 쓴다.
    parts, last_pct = [], -1
    for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens):
        parts.append(resp.text)
        pct = min(99, int(resp.generation_tokens / max_tokens * 100))
        if pct >= last_pct + 10:
            last_pct = pct
            progress(pct, note="요약 생성")
    progress(100, note="요약 생성")
    text = "".join(parts)
    (job_dir / "summary.md").write_text(text.strip(), encoding="utf-8")
    log(f"요약 완료: {time.time() - t0:.0f}초 → summary.md")
    del model, tokenizer
    _clear_mlx_cache(log)


STEP_FUNCS = {
    "normalize": step_normalize,
    "transcribe": step_transcribe,
    "diarize": step_diarize,
    "merge": step_merge,
    "summarize": step_summarize,
}
