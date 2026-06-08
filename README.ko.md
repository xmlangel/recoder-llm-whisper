# 회의록 파이프라인 (웹 UI)

> 🌐 [English](README.md) · [한국어](README.ko.md)

오디오에서 회의록을 만드는 개인용 파이프라인을 브라우저에서 실행·제어한다.
**전사: mlx-whisper** → **화자 분리: pyannote** → **병합** → **요약: mlx-lm**.

## 설치 (최초 1회)

```zsh
./setup.sh
```

pyannote는 게이트 모델이라 한 번만:

1. https://huggingface.co 로그인 → `pyannote/speaker-diarization-community-1` 약관 동의
2. Settings → Access Tokens (https://huggingface.co/settings/tokens) → **read** 토큰 발급
3. 토큰 등록 — 둘 중 하나:
   - **`.env` 파일** (권장): 프로젝트 루트에 `echo 'HF_TOKEN=hf_xxx' > .env` → `run.sh`가 자동 로드
   - 또는 셸 환경: `echo 'export HF_TOKEN="hf_xxx"' >> ~/.zshrc && source ~/.zshrc`

> `.env`는 `.gitignore`에 포함되어 커밋되지 않는다(토큰 유출 방지).

## 실행

```zsh
./run.sh                 # → http://127.0.0.1:8585  (개발: 코드 저장 시 자동 재기동)
RELOAD=0 ./run.sh        # 운영 모드 (자동 재기동 없음)
PORT=9000 ./run.sh       # 포트 변경
```

상단 내비게이션에서 ffmpeg / whisper / pyannote / mlx-lm / HF 토큰 상태를 확인할 수 있다.
오른쪽 위 토글로 한국어/English 전환.

## 사용

**실시간 녹음**: "녹음 시작" → 선택한 간격(15초 기본 / 30초 / 60초)마다 부분 전사가
자막처럼 표시됨(임시, 화자 분리 없음).
중지하면 자동으로 정식 파이프라인 실행. "시스템 오디오 포함"을 체크하면 화면/탭 공유로
Zoom 등 회의 소리도 함께 녹음(탭 공유 시 "오디오 공유" 체크 필수). 부분 전사 기록은 `live.txt`로 남는다.

**파일 업로드**:

1. 오디오(m4a/mp3/wav/mp4 등) 드래그 업로드 → 자동으로 전체 파이프라인 실행
2. 단계별 카드에서 개별 실행/재실행 가능 (예: 프롬프트 바꿔 요약만 다시)
3. 회의록(화자별)·요약·로그 탭으로 확인, 파일 다운로드

**진행 상황 / 중지**:

- 각 단계 카드에 **진행률 바**가 표시된다. 화자 분리는 내부 하위 단계
  (segmentation · speaker_counting · embeddings · discrete_diarization)별로 ✓/진행%/대기를
  분리해서 보여주고, 전사·요약도 진행률(또는 경과 추정)을 표시한다.
- 실행 중에는 **"■ 중지"** 버튼이 나타난다. 누르면 현재 단계를 협조적으로 멈추고
  이후 단계는 건너뛴다(상태: 중지됨).

옵션: 참석자 수(알면 정확도↑), Whisper 모델(turbo/정확도), 요약 LLM(14B/7B),
기술 용어 initial prompt, 요약 프롬프트, **화자 분리 MPS(GPU) 사용**(기본 켜짐 — 불안정하면 해제 시 CPU).

## 구조

```
app/
  main.py        # FastAPI 서버 (REST API)
  jobs.py        # 작업 큐 (단일 워커 — 메모리 보호, 상태 영속화, 진행률/중지)
  pipeline.py    # normalize → transcribe → diarize → merge → summarize
  live.py        # 실시간 녹음 부분 전사
  static/index.html  # 웹 UI
data/jobs/<id>/  # 작업별 산출물 (audio.wav, whisper.json, diarization.json,
                 #  transcript.txt/json, summary.md, job.log)
```

## 사용 모델 / 버전

| 단계 | 모델 (기본 → 대안) |
|---|---|
| 전사 | `mlx-community/whisper-large-v3-turbo` → `mlx-community/whisper-large-v3-mlx` |
| 화자 분리 | `pyannote/speaker-diarization-community-1` (게이트) |
| 요약 | `mlx-community/Qwen2.5-14B-Instruct-4bit` → `mlx-community/Qwen2.5-7B-Instruct-4bit` |

검증 환경 (Apple Silicon, MPS):

| 패키지 | 버전 |
|---|---|
| Python | 3.11.15 |
| mlx / mlx-whisper / mlx-lm | 0.31.2 / 0.4.3 / 0.31.3 |
| pyannote.audio | 4.0.4 |
| torch / torchaudio | 2.12.0 / 2.11.0 |
| fastapi / uvicorn | 0.136.3 / 0.49.0 |

> 전사·요약 LLM은 MLX로 GPU에서 실행, 화자 분리는 기본 MPS(불안정 시 CPU 폴백).
> `requirements.txt`는 버전 고정이 아니며, 위 버전으로 검증되었다.

## 트러블슈팅

| 증상 | 해결 |
|---|---|
| pyannote `Could not download` / `gated` | HF에서 모델 약관 동의 + read 토큰 재발급, `.env`의 `HF_TOKEN` 확인 |
| `.env`에 토큰 넣었는데 안 먹힘 | `run.sh`로 실행해야 자동 로드됨(직접 uvicorn 실행 시 미로드). 서버 재시작 |
| 화자 분리 MPS 에러 | 업로드 옵션에서 MPS 체크 해제 (CPU 사용). 로그에 자동 폴백 안내 |
| 화자 분리가 매우 느림 | CPU 실행 시 embeddings 단계가 길다. MPS(GPU) 옵션을 켜면 단축 |
| 메모리 빠듯 | 작업은 자동으로 순차 실행됨. 14B 대신 7B LLM 선택 |
| 첫 실행이 매우 느림 | 모델 다운로드 중 — 로그 탭에서 진행 확인 |
