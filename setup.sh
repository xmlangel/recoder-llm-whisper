#!/bin/zsh
# 회의록 파이프라인 — 최초 1회 설치
set -e
cd "$(dirname "$0")"

command -v ffmpeg >/dev/null || { echo "ffmpeg 설치 중..."; brew install ffmpeg; }

PY=python3.11
command -v $PY >/dev/null || PY=python3
echo "Python: $($PY --version)"

[ -d .venv ] || $PY -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

echo ""
echo "✓ 의존성 설치 완료."

# run.sh 와 동일하게 .env 를 읽어 HF_TOKEN 을 export (pyannote 게이트 + prefetch 용).
[ -f .env ] && { set -a; source .env; set +a; }
[ -z "$HF_TOKEN" ] && echo "⚠ HF_TOKEN이 없습니다. pyannote 약관 동의 후 .env 에  HF_TOKEN=hf_xxx  추가 (또는 export). 화자분리 모델은 건너뜁니다."

# 모델 프리페치 — 실행 시 다운로드 없이 바로 쓰도록 UI 선택 가능한 모든 모델을 미리 받는다.
# SKIP_MODELS=1 로 건너뛸 수 있고, SKIP_HEAVY=1 이면 대형(≥14B) LLM 은 제외한다. (멱등)
if [ "${SKIP_MODELS:-0}" = "0" ]; then
  echo ""
  echo "── 모델 프리페치 (HuggingFace 캐시, 최초 수십 GB·시간 소요) ──"
  python scripts/prefetch_models.py || echo "⚠ 일부 모델 프리페치 실패 — 첫 실행 때 자동 재시도됩니다."

  # 번역 모드(한↔영)용 Ollama 모델. ollama 설치 시에만.
  if command -v ollama >/dev/null; then
    echo "── Ollama 번역 모델(translategemma) 확인 ──"
    ollama list 2>/dev/null | grep -q '^translategemma' || ollama pull translategemma:latest || \
      echo "⚠ translategemma pull 실패 — 번역 모드 사용 시 수동으로: ollama pull translategemma:latest"
  else
    echo "⚠ ollama 미설치 — 한↔영 번역 모드는 ollama + translategemma 가 필요합니다."
  fi
fi

echo ""
echo "✓ 설치 완료."
echo "실행:  ./run.sh  →  http://127.0.0.1:8585"
