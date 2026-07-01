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
echo "✓ 설치 완료."
# run.sh 와 동일하게 .env 를 읽어 HF_TOKEN 존재 여부를 판정한다(경고 오탐 방지).
[ -f .env ] && { set -a; source .env; set +a; }
[ -z "$HF_TOKEN" ] && echo "⚠ HF_TOKEN이 없습니다. pyannote 약관 동의 후 .env 에  HF_TOKEN=hf_xxx  추가 (또는 export)"
echo "실행:  ./run.sh  →  http://127.0.0.1:8585"
