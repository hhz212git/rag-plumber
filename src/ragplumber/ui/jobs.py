"""A background job that runs the workflow for one run directory and keeps a status the UI can poll."""

from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path

from ..config import Config
from ..io import write_json
from ..workflow import STEPS, Cancelled, Progress, run_steps

LOG_LINES = 300


def explain(exc: BaseException, run_dir: Path | None = None) -> str:
    """A plain-language fix for the failures people actually hit."""
    text = f"{type(exc).__name__}: {exc}"
    low = text.lower()
    if "401" in low or "unauthorized" in low or "invalid api key" in low:
        return "The model endpoint rejected the API key. Check the key and restart the UI from a terminal where it is set."
    if "404" in low and ("model" in low or "11434" in low):
        return "The model server does not have this model. For Ollama, run `ollama pull <model>`."
    if "connecterror" in low or "connection refused" in low or "all connection attempts failed" in low:
        return "Could not reach the model server. Start it (for Ollama: `brew services start ollama`) and try again."
    quota = any(
        w in low for w in ("/ month", "per month", "monthly", "trial key", "quota", "insufficient_quota")
    )
    if quota and ("429" in low or "rate limit" in low or "insufficient_quota" in low):
        report = f"`ragplumber report {run_dir}`" if run_dir else "`ragplumber report` on this run's folder"
        return (
            "This API key has used up its quota (a Cohere trial key allows 1,000 calls a month), so waiting a minute "
            "won't help. Use a key with a higher limit, or wait for the quota to reset; finished work is kept and the "
            f"run picks up where it stopped. To see the results so far, run {report}."
        )
    if "429" in low or "rate limit" in low:
        return "The API is rate-limiting requests. Wait a minute and run again; finished work is kept."
    if "docs.jsonl" in low or "no such file" in low:
        return "A data file is missing. Run `ragplumber prepare genai-rag --out data/genai_rag` first."
    if "cuda" in low or "bitsandbytes" in low:
        return "This judge needs an NVIDIA GPU. Pick a config whose judge runs through Ollama."
    return "See the log below. Every step is resumable: fix the cause and run the same questions again."


class Job:
    def __init__(self, cfg: Config, steps: list[str]):
        self.cfg, self.id = cfg, cfg.name
        self.run_dir: Path = cfg.run_dir
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._saved = 0.0
        self.state = {
            "id": self.id,
            "status": "queued",
            "created": time.time(),
            "started": None,
            "ended": None,
            "steps": [
                {
                    "id": s.id,
                    "title": s.title,
                    "description": s.description,
                    "unit": s.unit,
                    "state": "pending" if s.id in steps else "skipped",
                    "total": None,
                    "done": 0,
                    "started": None,
                    "ended": None,
                    "message": "",
                }
                for s in STEPS
            ],
            "current": None,
            "log": [],
            "error": None,
        }
        self.steps = steps
        self.thread = threading.Thread(target=self._run, name=f"ragplumber-{self.id}", daemon=True)

    # --- state -----------------------------------------------------------------------------------------------------

    def _step(self, sid: str) -> dict:
        return next(s for s in self.state["steps"] if s["id"] == sid)

    def snapshot(self) -> dict:
        with self._lock:
            import copy

            return copy.deepcopy(self.state)

    def _save(self, force: bool = False) -> None:
        now = time.time()
        if force or now - self._saved > 0.5:
            self._saved = now
            write_json(self.run_dir / "status.json", self.snapshot())

    def _on_event(self, e: dict) -> None:
        with self._lock:
            step = self._step(e["step"]) if e.get("step") else None
            if e["type"] == "start" and step:
                step.update(state="running", total=e["total"], done=e["done"], started=e["t"], message="")
                self.state["current"] = e["step"]
            elif e["type"] == "tick" and step:
                step["done"] += 1
                if step["total"] is not None:
                    step["total"] = max(step["total"], step["done"])
                step["message"] = e["message"]
            elif e["type"] == "finish" and step:
                if step["total"] is not None:
                    step["done"] = step["total"]
                step.update(state="done", ended=e["t"], message=e["message"])
            if e.get("message") and e["type"] in ("log", "finish"):
                self.state["log"].append(
                    f"{time.strftime('%H:%M:%S', time.localtime(e['t']))}  {e['message']}"
                )
                del self.state["log"][:-LOG_LINES]
        self._save(force=e["type"] in ("start", "finish"))

    # --- running ---------------------------------------------------------------------------------------------------

    def start(self) -> None:
        self.thread.start()

    def cancel(self) -> None:
        self._cancel.set()

    def _run(self) -> None:
        with self._lock:
            self.state.update(status="running", started=time.time())
        progress = Progress(on_event=self._on_event, cancel_requested=self._cancel.is_set)
        try:
            run_steps(self.cfg, self.steps, progress)
            status = "done"
        except Cancelled:
            status = "cancelled"
        except BaseException as exc:  # report every failure to the UI
            status = "failed"
            with self._lock:
                self.state["error"] = {
                    "step": self.state["current"],
                    "message": f"{type(exc).__name__}: {exc}",
                    "hint": explain(exc, self.run_dir),
                }
                self.state["log"].append(traceback.format_exc(limit=3))
        with self._lock:
            for s in self.state["steps"]:
                if s["state"] == "running":
                    s.update(state="failed" if status == "failed" else "cancelled", ended=time.time())
                elif s["state"] == "pending" and status != "done":
                    s["state"] = "cancelled" if status == "cancelled" else "pending"
            self.state.update(status=status, ended=time.time(), current=None)
        self._save(force=True)


class JobManager:
    """One job at a time: the reader and judge are usually a single local model or a rate-limited API."""

    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def active(self) -> Job | None:
        with self._lock:
            return next((j for j in self.jobs.values() if j.thread.is_alive()), None)

    def start(self, cfg: Config, steps: list[str]) -> Job:
        with self._lock:
            if any(j.thread.is_alive() for j in self.jobs.values()):
                raise RuntimeError("a run is already in progress")
            job = Job(cfg, steps)
            self.jobs[job.id] = job
            job.start()
            return job

    def get(self, run_id: str) -> Job | None:
        return self.jobs.get(run_id)
