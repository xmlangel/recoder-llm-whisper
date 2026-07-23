# 실시간 번역 — 구현 결정과 작업 내역

- 작성: 2026-07-23 20:23 KST
- 대상: recoder-llm-whisper (M5 로컬 회의록 파이프라인 + 웹 UI)
- 브랜치: `feat/realtime-translate-fast`
- 참조앱: `xmlangel/co-translator` (저지연 실시간 번역기, OpenAI Realtime 기반)

## 배경과 목표

실시간 녹음 자막에 번역을 붙이되 응답을 최대한 빠르게 만드는 게 목표였다. 참조앱 co-translator가 같은 문제를 이미 리서치해 두 문서(`docs/lowest-latency-architecture-decision.md`, `docs/realtime-low-latency-research.md`)에 실측을 남겼고, 그 결론을 근거로 방향을 잡았다.

핵심 사실 하나: co-translator는 전용 클라우드 모델(`gpt-realtime-translate`)에 워밍·소켓 레이싱·10ms 청크·텍스트 전용 출력까지 다 넣고도 첫 타깃 델타 실측 최저가 718~881ms였고, 700ms 목표조차 안정적으로 못 맞췄다. 그래서 "100ms 번역"은 권위 있는 번역이 아니라 로컬 투기(브라우저 음성인식 interim + 구절 룩업 테이블)로만 흉내 낼 수 있는 값이고, 실제 번역은 그 뒤에 온다는 걸 전제로 삼았다.

## 방향 결정

- **기본은 로컬**을 유지한다. 이 프로젝트의 정체성은 "음성은 외부로 나가지 않는다"이므로 전사·번역이 전부 기기 안(mlx-whisper + Ollama translategemma)에서 돈다.
- **클라우드는 옵션**으로 붙이되 참조앱과 **동일 구조**로 만든다. 즉 서버가 자격 경계로 API 키를 쥐고, 브라우저가 24kHz PCM을 스트리밍하면 서버가 OpenAI Realtime으로 프록시해 타깃 텍스트만 돌려받는다.
- 앞단 구조 최적화(폴링 제거·청크 주기·스트리밍 표시)는 두 경로에 공통으로 적용한다.
- 구현 중 **서브 에이전트로 변경분을 실시간 검증**한다.

## 진단한 병목 (기존 구조)

라이브 번역 자체는 이미 있었는데 느린 원인은 엔진이 아니라 앞뒤 구조였다. 최악 체감 6~8초.

| 구간 | 기존 | 원인 |
|------|------|------|
| 청크 전송 | 기본 3초 | MediaRecorder `requestData` 주기 |
| 전사 | 수백 ms~수 초 | whisper 윈도우 |
| 번역 | 수백 ms | translategemma(비스트리밍) |
| 화면 반영 | 최대 3초 추가 | `pollLive` 3초 폴링 |

청크 3초 + 폴링 3초가 엔진과 무관하게 깔리는 순수 대기였다.

## 구현한 것

### 공통 (로컬·클라우드 양쪽)

- **폴링 → SSE 푸시.** `/api/record/{jid}/live/stream` (Server-Sent Events)로 상태가 바뀔 때마다 즉시 밀어낸다. 서버는 작업별 `seq` 카운터와 `threading.Event`로 변경을 알리고, 생성기가 그 이벤트를 기다렸다가 흘려보낸다. 3초 폴링 대기가 사라졌다.
- **청크 주기 하향.** 기본 전사 간격을 3초 → 1초로 바꿨다.
- **원문 즉시 표시 → 번역 점진 갱신.** 전사되면 `🗣 원문\n🌐 …`을 먼저 push하고, 번역 워커가 같은 줄을 토큰이 오는 대로 갱신한다.
- **자동 스크롤 토글.** 라이브 자막이 갱신될 때 맨 아래로 따라가는 자동 스크롤을 체크박스(`#rec-autoscroll`, 기본 켜짐)로 제어. 끄면 위로 올려 읽어도 새 자막에 끌려가지 않는다.
- **새로고침 백업/복원.** 라이브 자막이 새로고침에 사라지던 문제를 co-translator의 localStorage 백업 패턴(디바운스 1.5s + max-interval 5s)으로 해결. 녹음·미리보기 중 자막을 저장하고, 다음 로드에서 복원 배너(`#live-restore-banner`)로 되살린다(지우기 버튼). 세션이 실제로 열린 뒤에만 이전 백업을 지워 마이크 실패 시 복원본이 날아가지 않게 한다.
- **경계 단어 유실 방지.** 라이브 전사는 오디오를 윈도우로 잘라 독립 전사하는데, 경계에 걸친 단어가 반토막 나서 whisper가 버리는 문제(청크를 1초로 줄이며 더 심해짐)를 `_safe_cut`으로 해결. 윈도우 끝이 발화 도중이면 마지막 무음 지점까지만 전사하고 진행 중인 단어는 다음 회차로 넘겨 `processed`도 그만큼만 전진(중복 없음). 끝이 무음이거나 연속 발화(max_defer 3초 내 무음 없음)면 전체 처리.
- **시간 표시 토글.** 라이브 자막의 `[m:ss]` 타임스탬프 표시를 체크박스(`#rec-showtime`, 기본 켜짐)로 제어. 끄면 렌더 시 접두 타임스탬프만 제거(원본 lines·백업은 유지)하고 즉시 재렌더.

### 로컬 경로 (기본)

- Ollama translategemma를 **스트리밍(`stream:true`)**으로 바꿔 번역 토큰을 점진 표시(150ms throttle). 실패 시 비스트리밍 폴백.
- 방향은 기존 모드 그대로: `bilingual`(원문 언어 감지해 반대편), `ko2en`, `en2ko`.

### 클라우드 경로 (옵션, co-translator 구조 이식)

`app/realtime.py` 신규. FastAPI WebSocket `/api/realtime/translate`.

- 서버가 `OPENAI_API_KEY`를 쥐는 신뢰 경계(참조앱의 Electron main 역할).
- OpenAI `/v1/realtime/translations`(`gpt-realtime-translate`) 소켓을 열고 `session.update`로 출력 언어만 지정, `response.create`는 보내지 않음(통역 모드).
- 브라우저가 AudioWorklet으로 24kHz PCM16을 만들어 WS로 보내면 서버가 `input_audio_buffer.append`로 전달.
- `gpt-realtime-whisper` 병렬 전사 소켓으로 원문 자막(실패해도 번역은 계속).
- 번역 오디오는 무시하고 텍스트 델타만 화면에 흘림(text-only).
- 키·`websockets` 미비 시 `cloud_available()=False` → 프런트가 자동으로 로컬 폴백, 토글 비활성.
- 클라우드 모드에서도 녹음 webm은 계속 쌓여, 종료 시 로컬 오프라인 파이프라인(화자분리·요약)도 그대로 쓸 수 있다.

### 투기적 프리뷰 (옵트인, co-translator `speechPreview.ts`+`phrasePreview.ts` 이식)

전사 완료(로컬 1~2초) 전에 100ms대로 리딩엣지 자막을 먼저 보여주고, 확정 전사가 오면 흐릿한 프리뷰가 사라지는 레이어. 100ms "즉답"의 정체가 진짜 번역이 아니라 이 투기라는 점을 실제 코드로 구현한 것.

- **브라우저 음성인식 interim** — `createSpeechPreview()`가 `webkitSpeechRecognition`을 `interimResults`로 돌려 현재 발화를 즉시 리딩엣지(`#rec-preview`, 흐릿·이탤릭)에 표시.
- **구절 룩업 즉답** — `translateKnownPhrase()`가 흔한 한↔영 구절을 로컬 테이블로 즉시 번역 병기(서버 왕복 0). prefix 매칭·언어 필터 포함.
- **프라이버시 옵트인** — 브라우저 음성인식은 Chrome 등에서 음성을 제공사(구글)로 보낼 수 있어, 이 앱의 "음성 외부 유출 없음" 정체성과 충돌한다. 그래서 클라우드 토글과 동일하게 **기본 꺼짐 + 고지 문구**로 붙였다. 끄면 완전 로컬. 미지원 브라우저는 안내 후 무동작.
- **범위** — 로컬 모드 전용(클라우드는 `gpt-realtime-whisper` 자체 원문 스트림이 있어 제외). 발화 종료 1.8초 후 자동 소거.

### 서브 에이전트 검증

백엔드·프런트 변경분을 각각 `code-reviewer-analyst` 서브 에이전트로 병렬 정적 검증(스레드 안전성·SSE 종료·asyncio 정리·리소스 누수·기존 로컬 경로 회귀).

## 바뀐 파일

| 파일 | 내용 |
|------|------|
| `app/live.py` | SSE 인프라(`_events`·`_bump`·`stream_events`·`_finalized`), 스트리밍 번역 워커, 모든 상태 변경점에 push |
| `app/stt.py` | `translate_to_stream`·`_ollama_translate_stream`·`is_korean` |
| `app/realtime.py` (신규) | OpenAI Realtime 브리지(co-translator 구조) |
| `app/main.py` | SSE 엔드포인트, WebSocket 브리지 엔드포인트, `live_stt` 게이트, health에 `cloud_realtime` |
| `app/static/index.html` | SSE 소비(폴링 제거), 클라우드 토글 UI, AudioWorklet PCM + WS, 기본 청크 주기 1초 |
| `requirements.txt` | `websockets`(옵션) |

## 지연 개선

| | 기존 | 변경 후 |
|--|------|---------|
| 로컬 | 최악 6~8초 | 1~2초대 (폴링·청크 대기 제거 + 스트리밍 표시) |
| 클라우드(옵션) | — | co-translator 실측 기준 ~700~900ms 목표 |

sub-500ms는 로컬 특성상 어렵다. 그 구간은 로컬 투기 프리뷰로만 흉내 낼 수 있다(후속).

## 검증

- 계약 회귀 스위트 37개 전부 통과(`.venv-qa`, GPU 불필요).
- SSE 생성기·HTTP(TestClient) 스모크 통과(text/event-stream, `X-Accel-Buffering: no`).
- 클라우드 상태는 키 없을 때 안전하게 `available:false`로 폴백.

**스모크가 잡은 실제 결함 2건(수정 완료):**
1. `live.py`에 `json` import 누락 → 첫 SSE 프레임에서 `NameError`.
2. `stream_events`가 녹음 시작 직후(첫 청크 전, `_state` 부재)에 `done`을 즉시 내보내 EventSource가 닫힘 → 자막이 영영 안 옴. "시작 전"과 "종료됨"을 `_finalized` 집합으로 구분해 해결. clear-before-read로 lost-wakeup도 차단.

## 개발자 3축 리뷰(설계·구현·유지보수) 반영

별도로 개발자 관점 3축 리뷰(dev-code-review)를 돌려 액션 20건(P0 4·P1 9·P2 7)으로 합성하고, 큰 구조 리팩터 2건(구조화 레코드 전면 통일·LiveSession 객체화)을 뺀 나머지를 적용했다.

- **P0-1** finalize가 미번역 줄을 `🌐 …`로 박제하고 뒤늦은 번역을 유실하던 silent corruption → `_fill_pending_translations`로 저장 전 동기 채움.
- **P0-2** 방향 모드(ko2en/en2ko)가 whisper를 auto-detect로 강제해 짧은 한국어 창을 로마자로 오전사("Månd deung hanbom") → `_MODE_SRC_LANG`로 소스 언어 고정(whisper·qwen 양 경로).
- **P0-3** 클라우드 델타가 `.completed`까지 누적해 배로 표시 → 완료 이벤트는 권위값 리셋.
- **P0-4** 표시 포맷 3중 중복 → `_bi_body`/`_bi_line`(Python)·`fmtBiline`(JS) 헬퍼로 축소.
- **P1-5** 기본 전사 간격 1초→2초(균형). 1초 창은 whisper 정확도를 해쳐 로마자 환각 유발. UI에서 조절 가능(1s 빠름·3s 정확).
- **P1-7** 라이브 스트림 정리 3곳 분산 → `teardownRec(r)` 멱등 통합.
- **P1-8** peak/RMS/`_safe_cut` 순수 파이썬 480k 스캔 → numpy 우선 + audioop 폴백(`_peak_of`/`_rms_of`). 프로덕션은 numpy, 경량 `.venv-qa`는 audioop로 의존성 0.
- **P1-9** cleanup(DELETE) 후 SSE 무한 heartbeat → `stream_events`가 상태를 본 적 있으면(seen) done 종료.
- **P1-10** 번역 큐 무배압 → 상한 16, 초과 시 스킵(종료 시 finalize가 채움).
- **P1-11** 브리지 취소 태스크 예외 미회수 → `asyncio.gather(..., return_exceptions=True)`.
- **P1-12** 신규 코드 계약 테스트 22건 추가(`.venv-qa`, GPU 없이) — `_safe_cut`·`stream_events` 3-상태·`_whisper_lang` 매핑·`_fill_pending`·좀비/cleanup 가드·wav 왕복. 전체 37→59 통과.
- **P2** 조용한 예외에 로깅, 브리지 `open_timeout`, target 화이트리스트, 간격 라벨 정확도 표기 등.

**보류(테크리드 권고 — 다음 라이브 기능 붙을 때):** P1-6 라이브 줄 구조화 레코드(`{ts,src,tgt}`) 전면 통일, P1-13 `LiveSession` 객체화(동시성 코어). 지금 통짜 리팩터는 회귀 위험이라 미룸.

## QA 3축 앙상블 (3라운드 × 3모델) 반영

QA 관점 3축(긍정·부정·중립)을 opus·sonnet·haiku 세 모델로 각 1라운드씩, 총 9개 분석가 + 중재자 앙상블로 돌렸다. 통합 TC 61건, 여러 라운드에서 반복된 findings에 신뢰도 가중. 앙상블이 이전 수정이 놓친 실재 버그를 잡아 수정했다.

| 버그 | 등장 | 내용 | 수정 |
|------|------|------|------|
| X-1 | 2R | Ollama 다운 시 `translate_to`가 원문을 반환 → `_fill_pending`/`_stream_line`이 원문을 🌐 번역칸에 박제(P0-1 수정의 구멍) | 결과가 원문과 같거나 비면 `(번역 실패)` 표시. 테스트도 실제 실패 동작(원문 반환)으로 교체 |
| X-2 | 3R | 방향 모드가 단일 `#rec-lang`+`gatherOptions`로 오프라인 업로드에 누출 → 전사 언어 강제(비-한국어 파일 오전사) | `step_transcribe`가 번역 모드를 auto로 정규화(오프라인은 전체 파일이라 자동감지가 안전) |
| X-3 | 2R | finalize가 진행 중 워커 큐를 안 기다려 마지막 발화가 live.txt에서 유실 | pop 전 busy 최대 ~3초 대기(정식 transcript는 재전사라 무영향) |
| X-4 | 3R | qwen이 미지원 언어를 조용히 "Korean" 강제(whisper는 통과) | qwen 미지원 언어 → 자동감지(None), whisper와 일관 |
| X-5 | 1R | 더블-stop rename TOCTOU → `FileNotFoundError` 500 | rename `try/except` → False 반환(호출부 409) |
| X-6 | 1R | 환각 필터가 정상 반복 발화 오탐 드롭 | 미수정(보류) — 임계값 조정이 환각 방어를 약화. 문서화만 |

신규 계약 테스트 27건(X-1~X-5 회귀 포함)으로 `.venv-qa`에서 잠금, 전체 37→64 통과.

## 서브 에이전트 리뷰 반영 (구현 중 실시간 검증)

프런트 변경분을 `code-reviewer-analyst`로 정적 검증해 지적 7건 중 실질 결함 6건을 수정했다.

| 등급 | 지적 | 수정 |
|------|------|------|
| M | 업로드 미리보기 SSE가 녹음 시작 시 안 닫혀 같은 패널을 두 스트림이 덮어씀·누수 | `startRec` 진입 시 `previewSSE.close()` |
| M | 클라우드 실패 시 `live_stt=false`라 로컬 자막도 없이 화면이 죽음 | 실패 콜백으로 `live_stt` 재개 + 로컬 SSE 폴백 |
| M | `EventSource` 미지원 브라우저에서 녹음 자체가 중단 | `window.EventSource` 가드 후 폴백 폴링 |
| L | `AudioContext.sampleRate < 24000`이면 워클릿이 업샘플 못 함 | 감산 루프 `if` → `while`(업샘플) |
| L | 워클릿 blob URL 미회수 | `addModule` 후 `revokeObjectURL` |
| L | 언로드 경로에서 클라우드 WS·SSE 미정리 | `releaseOnUnload`에 정리 추가 |

검증 완료(no change): Int16 변환·transferable 버퍼·`renderLiveLines` 가드·record/preview done 처리 중복 없음·`ko2en`/`en2ko` 타깃 도출.

백엔드(SSE·asyncio 브리지)도 별도 `code-reviewer-analyst`로 검증했다. CRASH/오답급 신규 결함은 없었고, 누수 3건 + 저위험 2건을 수정했다.

| 등급 | 지적 | 수정 |
|------|------|------|
| Leak | `_events`·`_finalized`가 어디서도 정리 안 됨(잡마다 누수) + `_bump`이 죽은 잡의 Event를 재생성 | `_bump` None-가드(부활 금지), `cleanup()` 추가해 삭제 시 회수 |
| Leak | finalize 후 큐에 남은 `_work`가 `_st()`로 `_state`를 부활시켜 SSE `done` 종료를 무력화(좀비) | `schedule_transcribe`·`_work`에 `_finalized` 가드, finalize가 `_events.pop` |
| Leak | 업로드 프리뷰(`_stream_file`)가 상태를 전혀 정리 안 함 | finally에서 `_finalized`+`_events.pop`+`_state.pop`, 프런트 `onDone` 멱등 처리 |
| Low | 브리지 완료 태스크의 예외 미회수("never retrieved" 경고로 실제 에러 은폐) | `t.exception()`으로 회수 |
| Low | `source`(소스 언어) 파라미터가 받기만 하고 미사용 | 전사 세션 `input_audio_transcription.language`에 연결 |

검증 완료(no change): SSE lost-wakeup 없음(clear-before-read + seq 비교), 100% CPU 스핀 없음(모든 분기 `ev.wait` 블록), 번역 워커 IndexError/KeyError 없음(`_set_line` 가드), 기존 로컬 비클라우드 경로 계약 유지.

가드 회귀는 스모크로 확인(좀비 부활 방지·죽은 잡 Event 미생성·`cleanup` 회수).

투기적 프리뷰(신규)도 별도 리뷰로 6건 수정: (1) stop 후 도착하는 final 결과가 프리뷰를 되살리던 문제 → `onresult`에 `stopped` 가드, (2) `onerror` 부재로 권한 거부·오프라인 시 재시작 폭주 → 치명 에러 시 중단 + 재시작 백오프·캡, (3) 인식기 생성자 throw가 진행 중 녹음을 무너뜨리던 문제 → 호출부 try 격리, (4) rec 유실 시 인식기 방치 → `else sp.stop()`, (5) 자동소거 고아 타이머 → `rec.specTimer`로 정지 시 정리, (6) 구절 접두 매칭 오라벨 → 완전일치만.

## 남은 일 / 한계

- 클라우드 경로는 라이브 OpenAI 계정으로 실검증 필요(이벤트 스키마는 드리프트 대비해 관대하게 파싱하도록 작성).
- bilingual 클라우드 타깃은 UI 언어의 반대편으로 고정하는 휴리스틱이라, 화자가 예상과 반대 언어로 말하면 한쪽 방향이 무번역이 될 수 있음(원문 언어 기반 자동 방향은 후속).
- 로컬 sub-500ms용 투기 프리뷰(브라우저 음성인식 interim + 구절 룩업)는 후속.
- 클라우드 세션이 `input_audio_buffer.append`만으로 응답을 트리거하는지(server VAD/commit 필요 여부)는 라이브 API 실측 시 최우선 확인 항목. 번역 세션은 `turn_detection`류 필드를 거부하므로 함부로 추가하지 않음.
- 투기 프리뷰 구절 테이블은 흔한 인사·회의 상용구 위주(소규모). 도메인 상용구 확장은 필요 시.
- bilingual 투기 프리뷰 타깃은 발화의 한글 유무로 방향을 즉석 판정(구절 테이블 한정이라 오판 영향 작음).

> 이 개선의 성격: 번역 엔진이 빨라진 게 아니라 **번역 주변 구조(폴링→푸시·청크 주기·표시 방식)를 바꿔** 체감 지연을 줄인 것이다. 엔진 자체 지연(클라우드 실측 바닥 ~700ms)은 그대로다. 100ms대 "즉답"은 투기 프리뷰(브라우저 음성인식 interim + 구절 룩업)가 만드는 착시이며, 이번에 옵트인으로 구현했다.
