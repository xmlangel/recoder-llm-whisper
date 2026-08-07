#!/usr/bin/env python3
"""setup.sh 용 모델 프리페치 — 실행 시 다운로드 없이 바로 쓰도록 UI에서 선택 가능한
모든 모델을 미리 HuggingFace 캐시(~/.cache/huggingface)로 받아둔다.

- STT/LLM/Whisper: huggingface_hub.snapshot_download (download-only, GPU 로드 없음)
- pyannote(게이트): Pipeline.from_pretrained 로 의존 하위모델까지 해석 (HF_TOKEN 필요)
- 이미 캐시된 파일은 자동 skip(멱등). 개별 실패는 건너뛰고 마지막에 요약.

목록은 app/static/index.html 의 모델 <option> 과 app/pipeline.py·app/stt.py
기본값을 반영한다. UI 옵션을 추가/변경하면 아래 목록도 함께 갱신할 것.
환경변수 SKIP_HEAVY=1 이면 대형(≥14B) LLM 은 건너뛴다.
"""
import os
import sys

# --- 프로젝트 기본값을 코드에서 직접 읽어 drift 방지 -------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.pipeline import DEFAULT_OPTIONS          # noqa: E402
from app.stt import QWEN_REPOS                     # noqa: E402

SKIP_HEAVY = os.environ.get("SKIP_HEAVY") == "1"

# (repo_id, 라벨, 대략 크기) — snapshot_download 로 받는 일반 HF 저장소
HF_REPOS = [
    # STT — Qwen3-ASR (stt.QWEN_REPOS 에서 authoritative)
    *[(r, f"STT {k}", "~1.5–3.5GB") for k, r in QWEN_REPOS.items()],
    # STT — Whisper (기본 + UI 대안)
    (DEFAULT_OPTIONS["whisper_model"], "STT whisper (default)", "~1.6GB"),
    ("mlx-community/whisper-large-v3-mlx", "STT whisper-v3", "~3GB"),
    # LLM — 요약 (기본 + UI 대안). index.html <option value=...> 반영
    (DEFAULT_OPTIONS["llm_model"], "LLM (default)", "~4.5GB"),
    ("mlx-community/Qwen3-14B-4bit", "LLM Qwen3-14B", "~8GB"),
    ("mlx-community/EXAONE-3.5-7.8B-Instruct-4bit", "LLM EXAONE-7.8B", "~4.5GB"),
    ("mlx-community/Qwen2.5-14B-Instruct-4bit", "LLM Qwen2.5-14B (legacy)", "~8GB"),
]
# ≥14B 대형 LLM (SKIP_HEAVY 시 제외)
HEAVY = {"mlx-community/Qwen3-14B-4bit",
         "mlx-community/Qwen2.5-14B-Instruct-4bit"}

ok, failed, skipped = [], [], []


def _fetch_hf(repo, label, size):
    if SKIP_HEAVY and repo in HEAVY:
        print(f"  ⏭  {label} ({repo}) — SKIP_HEAVY", flush=True)
        skipped.append(repo)
        return
    from huggingface_hub import snapshot_download
    print(f"  ⬇  {label} ({repo}) {size} …", flush=True)
    try:
        snapshot_download(repo_id=repo)   # 캐시된 파일은 자동 skip
        ok.append(repo)
    except Exception as e:  # noqa: BLE001 — 개별 실패는 치명적이지 않음
        print(f"  ✗  {label} 실패: {type(e).__name__}: {e}", flush=True)
        failed.append(repo)


def _fetch_pyannote():
    repo = DEFAULT_OPTIONS["diarization_model"]
    token = os.environ.get("HF_TOKEN")
    if not token:
        print(f"  ⏭  화자분리 {repo} — HF_TOKEN 없음(게이트 모델), 건너뜀", flush=True)
        skipped.append(repo)
        return
    print(f"  ⬇  화자분리 {repo} (의존 하위모델 포함) …", flush=True)
    try:
        from pyannote.audio import Pipeline
        try:
            Pipeline.from_pretrained(repo, token=token)
        except TypeError:  # 구버전 인자명
            Pipeline.from_pretrained(repo, use_auth_token=token)
        ok.append(repo)
    except Exception as e:  # noqa: BLE001
        print(f"  ✗  화자분리 실패(약관 미동의?): {type(e).__name__}: {e}", flush=True)
        failed.append(repo)


def main():
    print("── 모델 프리페치 시작 (HuggingFace 캐시) ──", flush=True)
    for repo, label, size in HF_REPOS:
        _fetch_hf(repo, label, size)
    _fetch_pyannote()

    print("\n── 요약 ──", flush=True)
    print(f"  받음/캐시확인: {len(ok)}   건너뜀: {len(skipped)}   실패: {len(failed)}")
    if failed:
        print("  ⚠ 실패 목록(첫 실행 때 자동 재시도됨):")
        for r in failed:
            print(f"     - {r}")
    # 개별 실패가 있어도 setup 전체를 막지 않도록 exit 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
