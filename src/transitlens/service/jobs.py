"""Run analyses in the background and keep their status.

One analysis downloads a few hundred megabytes and takes minutes, so a web request cannot wait
for it. ``submit`` returns a job at once; the client polls ``get``. Asking again for a star that
is already queued or running returns the same job rather than starting a second download.
"""
from __future__ import annotations

import inspect
import logging
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

MAX_TIC_ID = 9_999_999_999  # TIC IDs have at most ten digits
QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"

RunFn = Callable[..., "tuple[dict, Path | None]"]  # run(tic_id[, progress]) -> (report, figure)


class QueueFull(Exception):
    """Too many analyses are waiting."""


@dataclass
class Job:
    id: str
    tic_id: int
    status: str = QUEUED
    stage: str | None = None  # what a running job is doing now (see payload.STAGES)
    created: float = 0.0
    started: float | None = None
    finished: float | None = None
    report: dict | None = None
    figure: Path | None = None
    error: str | None = None

    def to_dict(self, with_report: bool = True) -> dict:
        out = {"id": self.id, "tic_id": self.tic_id, "status": self.status, "stage": self.stage,
               "created": self.created, "started": self.started, "finished": self.finished,
               "error": self.error, "has_figure": self.figure is not None}
        if with_report:
            out["report"] = self.report
        return out


def validate_tic_id(value) -> int:
    """A TIC ID as an int, or ValueError. Booleans, floats with a fraction and text are refused."""
    whole = "The TIC ID must be a whole number."
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError(whole)
    try:
        number = int(str(value).strip()) if isinstance(value, str) else int(value)
    except (TypeError, ValueError):
        raise ValueError(whole) from None
    if not 1 <= number <= MAX_TIC_ID:
        raise ValueError(f"The TIC ID must be between 1 and {MAX_TIC_ID}.")
    return number


def explain_failure(error: BaseException) -> str:
    """A short message for the user. The full traceback goes to the log, not to the client."""
    text = str(error).strip().splitlines()[0] if str(error).strip() else ""
    text = text[:200]
    return f"The analysis failed ({type(error).__name__}{': ' + text if text else ''})."


class JobManager:
    def __init__(self, run: RunFn, max_workers: int = 2, max_pending: int = 10,
                 keep: int = 200, clock: Callable[[], float] = time.time) -> None:
        self._run, self._max_pending, self._keep, self._clock = run, max_pending, keep, clock
        self._reports_progress = "progress" in inspect.signature(run).parameters
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="analysis")
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = threading.Lock()

    def submit(self, tic_id: int) -> Job:
        tic_id = validate_tic_id(tic_id)
        with self._lock:
            for job in self._jobs.values():
                if job.tic_id == tic_id and job.status in (QUEUED, RUNNING):
                    return job
            pending = sum(job.status in (QUEUED, RUNNING) for job in self._jobs.values())
            if pending >= self._max_pending:
                raise QueueFull(f"{pending} analyses are already waiting; try again shortly.")
            job = Job(id=uuid.uuid4().hex, tic_id=tic_id, created=self._clock())
            self._jobs[job.id] = job
            self._trim()
        self._pool.submit(self._work, job)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def pending(self) -> int:
        with self._lock:
            return sum(job.status in (QUEUED, RUNNING) for job in self._jobs.values())

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait, cancel_futures=True)

    def _trim(self) -> None:
        """Forget the oldest finished jobs beyond ``keep`` (never a queued or running one)."""
        for job_id in [j.id for j in self._jobs.values() if j.status in (DONE, FAILED)]:
            if len(self._jobs) <= self._keep:
                break
            del self._jobs[job_id]

    def _work(self, job: Job) -> None:
        job.status, job.started = RUNNING, self._clock()
        try:
            if self._reports_progress:
                report, figure = self._run(job.tic_id, progress=lambda stage: setattr(
                    job, "stage", stage))
            else:
                report, figure = self._run(job.tic_id)
            job.report, job.figure, job.status, job.stage = report, figure, DONE, None
        except Exception as error:
            log.exception("analysis of TIC %s failed", job.tic_id)
            job.error, job.status = explain_failure(error), FAILED
        finally:
            job.finished = self._clock()
