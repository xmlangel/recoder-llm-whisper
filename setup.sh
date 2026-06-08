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
[ -z "$HF_TOKEN" ] && echo "⚠ HF_TOKEN이 없습니다. pyannote 약관 동의 후:  export HF_TOKEN=hf_xxx  (~/.zshrc에 추가)"
echo "실행:  ./run.sh  →  http://127.0.0.1:8585"
