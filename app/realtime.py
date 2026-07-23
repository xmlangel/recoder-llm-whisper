"""클라우드 실시간 번역 브리지 (옵션) — co-translator 구조 이식.

기본 파이프라인은 전부 로컬(mlx-whisper + Ollama)이다. 이 모듈은 **옵션**으로만
동작하며, 참조앱 co-translator 의 저지연 구조를 그대로 따른다:

  브라우저(AudioWorklet 24kHz PCM16) --WS--> 우리 서버(신뢰 자격 경계, OPENAI_API_KEY 보관)
      --WS--> OpenAI /v1/realtime/translations (gpt-realtime-translate)
      + 병렬 /v1/realtime transcription (gpt-realtime-whisper, 원문 자막)
  <-- target 텍스트 델타 / source 전사 델타 --

핵심 원칙(참조앱과 동일):
- 서버가 API 키를 쥐고 브라우저엔 노출하지 않는다(Electron main = 우리의 FastAPI).
- session.update 로 출력 언어만 지정, response.create 는 보내지 않는다(통역 모드).
- 번역 오디오는 무시하고 텍스트만 화면에 흘린다(text-only).
- 소켓을 미리 열어(warming) 첫 발화 지연을 줄인다.

키가 없거나 websockets 미설치면 cloud_available()=False → 프런트가 로컬로 폴백.
이 브리지는 라이브 OpenAI 계정으로 검증이 필요하다(이벤트 스키마는 관대하게 파싱).
"""
from __future__ import annotations

import asyncio
import base64
import json
import os

OPENAI_WS = "wss://api.openai.com/v1/realtime"
TRANSLATE_MODEL = os.environ.get("OPENAI_REALTIME_MODEL", "gpt-realtime-translate")
TRANSCRIBE_MODEL = os.environ.get("OPENAI_TRANSCRIBE_MODEL", "gpt-realtime-whisper")

# 출력 언어 코드 → OpenAI 가 기대하는 언어명(관대하게)
_LANG_NAME = {"ko": "Korean", "en": "English", "ja": "Japanese", "zh": "Chinese"}


def _api_key() -> str | None:
    return os.environ.get("OPENAI_API_KEY") or None


def _have_websockets() -> bool:
    try:
        import websockets  # noqa: F401
        return True
    except Exception:
        return False


def cloud_available() -> bool:
    """클라우드 실시간 번역을 쓸 수 있는지(키 + websockets)."""
    return bool(_api_key()) and _have_websockets()


def status() -> dict:
    return {
        "available": cloud_available(),
        "has_key": bool(_api_key()),
        "has_websockets": _have_websockets(),
        "translate_model": TRANSLATE_MODEL,
        "transcribe_model": TRANSCRIBE_MODEL,
    }


async def _open_openai(url: str):
    """OpenAI Realtime WS 연결. websockets 버전차(additional/extra headers) 흡수."""
    import websockets
    headers = {
        "Authorization": f"Bearer {_api_key()}",
        "OpenAI-Beta": "realtime=v1",
    }
    try:  # websockets >= 12
        return await websockets.connect(url, additional_headers=headers,
                                        max_size=None, ping_interval=20, open_timeout=8)
    except TypeError:  # 구버전
        return await websockets.connect(url, extra_headers=headers,
                                        max_size=None, ping_interval=20, open_timeout=8)


def _extract_text(obj: dict) -> str:
    """이벤트에서 텍스트 델타를 관대하게 추출(스키마 드리프트 내성)."""
    for k in ("delta", "text", "transcript"):
        v = obj.get(k)
        if isinstance(v, str) and v:
            return v
    return ""


async def bridge(client_ws, target: str = "en", source: str | None = None):
    """FastAPI WebSocket <-> OpenAI Realtime 브리지 본체.

    client_ws: starlette WebSocket (이미 accept 된 상태).
    브라우저 메시지: {"type":"audio","data":"<b64 pcm16 24k>"} | {"type":"stop"}
    서버→브라우저: {"type":"target"|"source","text":<누적>,"delta":<조각>}
                  | {"type":"status","state":...} | {"type":"error","message":...}
    """
    if not cloud_available():
        await client_ws.send_json({"type": "error",
            "message": "cloud not configured (OPENAI_API_KEY / websockets)"})
        return

    tgt_name = _LANG_NAME.get(target)          # 알려진 언어만(화이트리스트), 아니면 영어
    if tgt_name is None:
        tgt_name = "English"
    tr_sock = None
    asr_sock = None
    acc = {"target": "", "source": ""}
    try:
        # ── 번역 소켓(주) — 출력 언어만 지정, response.create 없음 ──
        tr_sock = await _open_openai(f"{OPENAI_WS}/translations?model={TRANSLATE_MODEL}")
        await tr_sock.send(json.dumps({
            "type": "session.update",
            "session": {"audio": {"output": {"language": tgt_name}}},
        }))
        # ── 전사 소켓(원문 자막) — 있으면 좋고 실패해도 번역은 계속 ──
        try:
            asr_sock = await _open_openai(f"{OPENAI_WS}?intent=transcription")
            asr_cfg = {"model": TRANSCRIBE_MODEL}
            if source:                       # 소스 언어 힌트(자동감지 대신 지정)
                asr_cfg["language"] = source
            await asr_sock.send(json.dumps({
                "type": "session.update",
                "session": {"input_audio_transcription": asr_cfg},
            }))
        except Exception:
            asr_sock = None

        await client_ws.send_json({"type": "status", "state": "ready"})

        async def pump_openai(sock, kind):
            """OpenAI 이벤트를 읽어 텍스트 델타만 브라우저로 relay(오디오 무시)."""
            async for raw in sock:
                try:
                    obj = json.loads(raw)
                except ValueError:
                    continue
                et = obj.get("type", "")
                if "audio" in et and "transcript" not in et and "text" not in et:
                    continue  # 번역/전사 오디오 델타는 버림(text-only)
                if et.endswith(".delta"):
                    piece = _extract_text(obj)
                    if piece:
                        acc[kind] += piece      # 증분만 누적
                        await client_ws.send_json(
                            {"type": kind, "text": acc[kind], "delta": piece})
                elif et.endswith(".completed") or et.endswith(".done") or "transcript" in et:
                    # 완료 이벤트는 보통 전체본을 싣는다 → 누적에 더하면 배로 표시된다.
                    # 권위값으로 리셋(중복 가산 방지). 증분이 아니면 무시.
                    full = _extract_text(obj)
                    if full:
                        acc[kind] = full
                        await client_ws.send_json(
                            {"type": kind, "text": acc[kind], "delta": ""})
                elif et == "error":
                    await client_ws.send_json(
                        {"type": "error", "message": str(obj.get("error") or obj)})

        async def pump_client():
            """브라우저 PCM 을 두 소켓에 input_audio_buffer.append 로 전달."""
            while True:
                msg = await client_ws.receive_json()
                mt = msg.get("type")
                if mt == "audio":
                    b64 = msg.get("data") or ""
                    ev = json.dumps({"type": "input_audio_buffer.append", "audio": b64})
                    await tr_sock.send(ev)
                    if asr_sock is not None:
                        try:
                            await asr_sock.send(ev)
                        except Exception:
                            pass
                elif mt == "stop":
                    return

        tasks = [asyncio.create_task(pump_client()),
                 asyncio.create_task(pump_openai(tr_sock, "target"))]
        if asr_sock is not None:
            tasks.append(asyncio.create_task(pump_openai(asr_sock, "source")))
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        # 취소된 코루틴이 닫히는 소켓에 send 하다 나는 예외까지 회수(never-retrieved 경고 방지)
        await asyncio.gather(*pending, return_exceptions=True)
        for t in done:
            t.exception()
    except Exception as e:
        try:
            await client_ws.send_json({"type": "error", "message": str(e)[:300]})
        except Exception:
            pass
    finally:
        for s in (tr_sock, asr_sock):
            if s is not None:
                try:
                    await s.close()
                except Exception:
                    pass
