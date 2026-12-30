"""``ragplumber ui``: a local web app to pick questions, follow a run step by step, and open its dashboard.

Standard library only. It binds to 127.0.0.1, answers only requests addressed to localhost, and accepts JSON
POSTs only (so other web pages cannot drive it).
"""

from __future__ import annotations

import json
import mimetypes
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ..config import load_config
from ..io import read_json
from ..workflow import OPTIONAL, STEP_IDS, STEPS
from .jobs import JobManager
from .setup import (
    create_run,
    discover_configs,
    estimate_calls,
    list_runs,
    question_list,
    readiness,
    safe_name,
)


class App:
    def __init__(self, config_roots: list[Path]):
        self.roots = config_roots
        self.jobs = JobManager()

    def configs(self) -> list[dict]:
        return discover_configs(self.roots)

    def config_path(self, path: str) -> Path:
        """Only configs the UI discovered may be used: requests cannot point it at other files."""
        for c in self.configs():
            if c["path"] == path:
                return Path(path)
        raise LookupError("unknown config")

    def output_dirs(self) -> list[Path]:
        dirs = []
        for c in self.configs():
            try:
                cfg = load_config(c["path"])
                dirs.append(cfg.path(cfg.output_dir))
            except Exception:
                continue
        return dirs

    def run_dir(self, run_id: str) -> Path:
        job = self.jobs.get(run_id)
        if job:
            return job.run_dir
        for r in list_runs(self.output_dirs()):
            if r["id"] == run_id:
                return Path(r["dir"])
        raise LookupError("unknown run")

    # --- API ---------------------------------------------------------------------------------------------------------

    def setup(self, path: str) -> dict:
        cfg = load_config(self.config_path(path))
        return {
            "config": path,
            "name": cfg.name,
            "questions": question_list(cfg),
            "readiness": readiness(cfg),
            "steps": [
                {"id": s.id, "title": s.title, "description": s.description, "optional": s.id in OPTIONAL}
                for s in STEPS
            ],
            "suggested_name": time.strftime(f"{safe_name(cfg.name)}-%m%d-%H%M"),
        }

    def estimate(self, body: dict) -> dict:
        cfg = load_config(self.config_path(body["config"]))
        return estimate_calls(cfg, [str(q) for q in body.get("qids", [])], body.get("steps", []))

    def start(self, body: dict) -> dict:
        path = self.config_path(body["config"])
        qids = [str(q) for q in body.get("qids", [])]
        if not qids:
            raise ValueError("choose at least one question")
        cfg_base = load_config(path)
        scorable = {q["qid"] for q in question_list(cfg_base) if q["scorable"]}
        if bad := [q for q in qids if q not in scorable]:
            raise ValueError(
                f"these questions have no gold answers and can't be scored: {', '.join(bad[:10])}"
            )
        steps = [s for s in STEP_IDS if s not in OPTIONAL or s in set(body.get("steps", []))]
        cfg, _ = create_run(path, qids, body.get("name") or "", steps)
        job = self.jobs.start(cfg, steps)
        return {"id": job.id}

    def status(self, run_id: str) -> dict:
        job = self.jobs.get(run_id)
        if job:
            st = job.snapshot()
        else:
            st = read_json(self.run_dir(run_id) / "status.json") or {
                "id": run_id,
                "status": "unknown",
                "steps": [],
            }
            if st.get("status") in ("running", "queued"):  # the server stopped while it ran
                st["status"] = "interrupted"
        st["has_report"] = (self.run_dir(run_id) / "report.html").exists()
        meta = read_json(self.run_dir(run_id) / "ui_run.json") or {}
        st["n_questions"] = len(meta.get("qids", []))
        st["base_config"] = meta.get("base_config")
        return st

    def runs(self) -> list[dict]:
        out = list_runs(self.output_dirs())
        for r in out:
            if job := self.jobs.get(r["id"]):  # the job knows first; status.json lags behind it
                r["status"] = job.snapshot()["status"]
            elif r["status"] in ("running", "queued"):  # the server stopped while it ran
                r["status"] = "interrupted"
        return out


def _static(name: str) -> bytes:
    return (resources.files("ragplumber.ui") / "static" / name).read_bytes()


class Handler(BaseHTTPRequestHandler):
    app: App
    server_version = "ragplumber-ui"

    def log_message(self, fmt, *args) -> None:  # keep the terminal quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _error(self, code: int, message: str) -> None:
        self._json({"error": message}, code)

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        return host in {"localhost", "127.0.0.1", "::1"}

    def do_GET(self) -> None:
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "forbidden")
        url = urlparse(self.path)
        parts = [p for p in url.path.split("/") if p]
        q = parse_qs(url.query)
        try:
            if not parts:
                return self._send(200, _static("index.html"), "text/html; charset=utf-8")
            if parts == ["api", "configs"]:
                return self._json(self.app.configs())
            if parts == ["api", "setup"]:
                return self._json(self.app.setup(q["config"][0]))
            if parts == ["api", "runs"]:
                return self._json(self.app.runs())
            if len(parts) == 3 and parts[:2] == ["api", "runs"]:
                return self._json(self.app.status(parts[2]))
            if len(parts) >= 3 and parts[0] == "runs":
                root = self.app.run_dir(parts[1]).resolve()
                target = (root / "/".join(parts[2:])).resolve()
                allowed = target.name == "report.html" or target.parent == root / "figures"
                if not allowed or not target.is_relative_to(root) or not target.is_file():
                    return self._error(HTTPStatus.NOT_FOUND, "not found")
                ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                return self._send(200, target.read_bytes(), ctype)
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        except (LookupError, KeyError) as e:
            return self._error(HTTPStatus.NOT_FOUND, str(e))
        except Exception as e:
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")

    def do_POST(self) -> None:
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "forbidden")
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            return self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send JSON")
        parts = [p for p in urlparse(self.path).path.split("/") if p]
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n <= 1_000_000 else {}
            if parts == ["api", "estimate"]:
                return self._json(self.app.estimate(body))
            if parts == ["api", "runs"]:
                return self._json(self.app.start(body), HTTPStatus.CREATED)
            if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "cancel":
                job = self.app.jobs.get(parts[2])
                if not job:
                    return self._error(HTTPStatus.NOT_FOUND, "not running")
                job.cancel()
                return self._json({"ok": True})
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        except RuntimeError as e:
            return self._error(HTTPStatus.CONFLICT, str(e))
        except (LookupError, KeyError, ValueError) as e:
            return self._error(HTTPStatus.BAD_REQUEST, str(e))
        except Exception as e:
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")


def make_server(config_roots: list[Path], port: int = 8765) -> ThreadingHTTPServer:
    app = App([Path(p) for p in config_roots])
    handler = type("BoundHandler", (Handler,), {"app": app})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    server.app = app  # type: ignore[attr-defined]
    return server


def serve(config_roots: list[Path], port: int = 8765, open_browser: bool = True, echo=print) -> None:
    server = make_server(config_roots, port)
    url = f"http://localhost:{server.server_address[1]}/"
    echo(f"RAG Plumber is running at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        echo("stopped")
    finally:
        server.server_close()
