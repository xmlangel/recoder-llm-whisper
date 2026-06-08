#!/bin/zsh
# 웹 서버 실행 → http://127.0.0.1:8585
cd "$(dirname "$0")"
source .venv/bin/activate
# .env 자동 로딩 (HF_TOKEN 등). set -a 로 source 중 설정되는 변수를 모두 export.
[ -f .env ] && { set -a; source .env; set +a; }

# 코드 변경 시 자동 재기동 (개발 편의). RELOAD=0 으로 끄면 운영용.
# data/ 의 작업 산출물 쓰기에 재시작되지 않도록 소스 디렉터리(app/)만 감시한다.
RELOAD_ARGS=(--reload --reload-dir app)
[ "${RELOAD:-1}" = "0" ] && RELOAD_ARGS=()
exec uvicorn app.main:app --host 127.0.0.1 --port "${PORT:-8585}" "${RELOAD_ARGS[@]}"
