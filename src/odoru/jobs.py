"""Background jobs for long renders so MCP calls return immediately."""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Job:
    id: str
    kind: str
    params: dict
    state: str = "queued"  # queued | running | done | failed
    stage: str = ""
    progress: float = 0.0
    message: str = ""
    log: deque = field(default_factory=lambda: deque(maxlen=60))
    result: Any = None
    error: str | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None

    def update(self, stage: str, frac: float, msg: str = "") -> None:
        self.stage = stage
        self.progress = max(self.progress, min(1.0, float(frac)))
        self.message = msg
        if msg:
            self.log.append(f"[{time.strftime('%H:%M:%S')}] {stage}: {msg}")

    def view(self, log_lines: int = 15) -> dict:
        now = time.time()
        elapsed = (self.finished or now) - (self.started or now)
        eta = None
        if self.state == "running" and self.progress > 0.08:
            eta = round(elapsed * (1 - self.progress) / self.progress)
        return {
            "job_id": self.id,
            "kind": self.kind,
            "state": self.state,
            "stage": self.stage,
            "progress": round(self.progress, 3),
            "message": self.message,
            "elapsed_s": round(elapsed, 1),
            "eta_s": eta,
            "log_tail": list(self.log)[-log_lines:],
            "result": self.result,
            "error": self.error,
        }


class JobManager:
    def __init__(self, max_parallel: int = 1):
        self.jobs: dict[str, Job] = {}
        self._sem = threading.Semaphore(max_parallel)  # one Blender at a time by default
        self._lock = threading.Lock()

    def submit(self, kind: str, fn: Callable[..., Any], params: dict) -> Job:
        job = Job(id=uuid.uuid4().hex[:10], kind=kind, params=params)
        with self._lock:
            self.jobs[job.id] = job

        def run():
            with self._sem:
                job.state = "running"
                job.started = time.time()
                job.update("start", 0.0, "started")
                try:
                    job.result = fn(progress=job.update, **params)
                    job.state = "done"
                    job.progress = 1.0
                    job.update("done", 1.0, "finished")
                except Exception as e:  # noqa: BLE001
                    job.state = "failed"
                    job.error = f"{type(e).__name__}: {e}"
                    job.log.append(traceback.format_exc()[-1500:])
                finally:
                    job.finished = time.time()

        threading.Thread(target=run, daemon=True, name=f"odoru-{kind}-{job.id}").start()
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def list(self) -> list[dict]:
        return [{"job_id": j.id, "kind": j.kind, "state": j.state, "progress": round(j.progress, 3)}
                for j in sorted(self.jobs.values(), key=lambda j: j.created)]
