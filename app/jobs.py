"""작업(Job) 관리: 생성, 큐잉, 백그라운드 실행(단일 워커), 상태 영속화."""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import traceback
import uuid
from pathlib import Path

from . import pipeline

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
JOBS_DIR = DATA_DIR / "jobs"


class JobCancelled(Exception):
    """사용자가 중지를 요청해 단계 실행을 협조적으로 중단할 때 발생."""


class JobManager:
    def __init__(self):
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        self._q: "queue.Queue[tuple[str, list[str]]]" = queue.Queue()
        self._lock = threading.Lock()
        self._cancel: set[str] = set()      # 중지 요청된 작업 id
        self.current_job_id: str | None = None
        # 재시작 시 running으로 남은 상태 복구
        for meta in self._iter_metas():
            changed = False
            if meta.get("status") in ("running", "queued"):
                meta["status"] = "error"
                changed = True
            for st in meta.get("steps", {}).values():
                if st.get("status") in ("running", "queued"):
                    st["status"] = "error"
                    st["error"] = "서버 재시작으로 중단됨"
                    changed = True
            if changed:
                self._save(meta)
        threading.Thread(target=self._worker, daemon=True).start()

    # ── 저장/조회 ──────────────────────────────────────────
    def job_dir(self, jid: str) -> Path:
        return JOBS_DIR / jid

    def _meta_path(self, jid: str) -> Path:
        return self.job_dir(jid) / "job.json"

    def _save(self, meta: dict):
        # 원자적 쓰기: 임시 파일에 기록 후 os.replace 로 교체.
        # 비원자적 write_text 는 워커가 저장하는 도중 HTTP 리더(GET /api/jobs/{id})가
        # 빈/부분 파일을 읽어 JSONDecodeError(간헐 500)를 낼 수 있다. 진행률을 자주
        # 저장하면 이 race 가 더 잦아지므로 교체 방식으로 막는다.
        p = self._meta_path(meta["id"])
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, p)

    def _iter_metas(self):
        for p in JOBS_DIR.glob("*/job.json"):
            try:
                yield json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue

    def get(self, jid: str) -> dict | None:
        p = self._meta_path(jid)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def list(self) -> list[dict]:
        return sorted(self._iter_metas(), key=lambda m: m["created"], reverse=True)

    def delete(self, jid: str) -> bool:
        d = self.job_dir(jid)
        if not d.exists():
            return False
        if self.current_job_id == jid:
            raise RuntimeError("실행 중인 작업은 삭제할 수 없습니다")
        import shutil
        shutil.rmtree(d)
        return True

    # ── 생성/실행 ──────────────────────────────────────────
    def create(self, filename: str, options: dict) -> dict:
        jid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        d = self.job_dir(jid)
        d.mkdir(parents=True)
        opts = dict(pipeline.DEFAULT_OPTIONS)
        opts.update({k: v for k, v in (options or {}).items() if v is not None})
        meta = {
            "id": jid,
            "name": filename,
            "created": time.time(),
            "status": "idle",
            "options": opts,
            "steps": {s: {"status": "pending"} for s in pipeline.STEPS},
        }
        self._save(meta)
        return meta

    def update_options(self, jid: str, options: dict) -> dict:
        with self._lock:
            meta = self.get(jid)
            if not meta:
                raise KeyError(jid)
            meta["options"].update(options or {})
            self._save(meta)
            return meta

    def enqueue(self, jid: str, steps: list[str]) -> dict:
        steps = [s for s in pipeline.STEPS if s in steps]  # 파이프라인 순서 보장
        if not steps:
            raise ValueError("실행할 단계가 없습니다")
        with self._lock:
            meta = self.get(jid)
            if not meta:
                raise KeyError(jid)
            if meta["status"] in ("queued", "running"):
                raise RuntimeError("이미 실행 중이거나 대기 중인 작업입니다")
            for s in steps:
                meta["steps"][s] = {"status": "queued"}
            meta["status"] = "queued"
            self._cancel.discard(jid)      # 재실행 시 이전 중지 요청 해제
            self._save(meta)
        self._q.put((jid, steps))
        return meta

    def cancel(self, jid: str) -> bool:
        """실행 중/대기 중 작업에 중지를 요청한다. 워커가 단계 경계 또는 진행 콜백에서 협조적으로 멈춘다."""
        meta = self.get(jid)
        if not meta or meta.get("status") not in ("running", "queued"):
            return False
        self._cancel.add(jid)
        return True

    # ── 로그 ──────────────────────────────────────────────
    def _log(self, jid: str, msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with open(self.job_dir(jid) / "job.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def log_tail(self, jid: str, lines: int = 80) -> list[str]:
        p = self.job_dir(jid) / "job.log"
        if not p.exists():
            return []
        return p.read_text(encoding="utf-8").splitlines()[-lines:]

    # ── 진행률 ────────────────────────────────────────────
    def _make_progress(self, jid: str, step: str):
        """단계 함수에 넘길 progress(pct, note="", sub=None) 콜백.

        - 중지 요청 시 JobCancelled 를 던져 단계를 협조적으로 중단시킨다(diarize 훅·summarize 루프).
        - sub: 하위 단계 상태 리스트([{name,status,progress}])를 함께 저장(화자 분리 세부 표시용).
        """
        last = {"pct": -1, "sub": None}

        def progress(pct, note="", sub=None):
            if jid in self._cancel:
                raise JobCancelled()
            pct = max(0, min(100, int(pct)))
            if pct == last["pct"] and sub == last["sub"] and not note:
                return                       # 변화 없으면 저장 생략(디스크 절약)
            last["pct"], last["sub"] = pct, sub
            meta = self.get(jid)
            if not meta or step not in meta.get("steps", {}):
                return
            meta["steps"][step]["progress"] = pct
            if note:
                meta["steps"][step]["note"] = note
            if sub is not None:
                meta["steps"][step]["substeps"] = sub
            self._save(meta)

        return progress

    # ── 워커 (한 번에 1개 작업 — 메모리 보호) ─────────────
    def _worker(self):
        while True:
            jid, steps = self._q.get()
            self.current_job_id = jid
            try:
                self._run(jid, steps)
            finally:
                self.current_job_id = None
                self._q.task_done()

    def _run(self, jid: str, steps: list[str]):
        meta = self.get(jid)
        if not meta:
            return
        meta["status"] = "running"
        self._save(meta)
        log = lambda msg: self._log(jid, msg)
        failed = cancelled = False
        total_steps = len(steps)
        try:
            for idx, s in enumerate(steps, 1):
                meta = self.get(jid)
                if not cancelled and jid in self._cancel:   # 단계 경계 중지 확인
                    cancelled = True
                if failed or cancelled:
                    meta["steps"][s] = {"status": "skipped"}
                    self._save(meta)
                    log(f"━━ [{idx}/{total_steps}] {pipeline.STEP_LABELS[s]} 건너뜀")
                    continue
                meta["steps"][s] = {"status": "running", "started": time.time(),
                                    "progress": 0}
                self._save(meta)
                log(f"━━ [{idx}/{total_steps}] {pipeline.STEP_LABELS[s]} 시작")
                progress = self._make_progress(jid, s)
                try:
                    pipeline.STEP_FUNCS[s](self.job_dir(jid), meta["options"], log, progress)
                    meta = self.get(jid)
                    meta["steps"][s].update(status="done", ended=time.time(), progress=100)
                    for x in meta["steps"][s].get("substeps", []):   # 하위 단계도 완료 처리
                        x.update(status="done", progress=100)
                    self._save(meta)
                except JobCancelled:
                    log(f"■ [{idx}/{total_steps}] {pipeline.STEP_LABELS[s]} 중지됨")
                    meta = self.get(jid)
                    meta["steps"][s].update(status="cancelled", ended=time.time())
                    self._save(meta)
                    cancelled = True
                except Exception as e:
                    log(f"오류: {e}")
                    log(traceback.format_exc().splitlines()[-1])
                    meta = self.get(jid)
                    meta["steps"][s].update(
                        status="error", ended=time.time(), error=str(e)[:500])
                    self._save(meta)
                    failed = True
        finally:
            self._cancel.discard(jid)
        meta = self.get(jid)
        meta["status"] = "cancelled" if cancelled else ("error" if failed else "done")
        self._save(meta)
        log("■ 작업 중지됨" if cancelled else ("작업 실패" if failed else "✓ 작업 완료"))


manager = JobManager()
