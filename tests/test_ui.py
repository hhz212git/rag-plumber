from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from ragplumber.cli import app as cli_app
from ragplumber.config import load_config
from ragplumber.io import read_json
from ragplumber.ui.jobs import Job, explain
from ragplumber.ui.server import make_server
from ragplumber.ui.setup import (
    create_run,
    discover_configs,
    estimate_calls,
    question_list,
    readiness,
    safe_name,
)
from ragplumber.workflow import STEP_IDS, Cancelled, Progress, run_steps


@pytest.fixture
def toy(tmp_path):
    CliRunner().invoke(cli_app, ["init-toy", str(tmp_path / "toy")])
    cfg_path = tmp_path / "toy" / "toy.yaml"
    # a sibling file of questions without gold answers, as the GenAI RAG benchmark has
    (tmp_path / "toy" / "toy_validation.jsonl").write_text((tmp_path / "toy" / "toy.jsonl").read_text())
    (tmp_path / "toy" / "toy_test.jsonl").write_text(json.dumps({"qid": "q9", "question": "Who won?"}) + "\n")
    text = cfg_path.read_text().replace("dataset: toy.jsonl", "dataset: toy_validation.jsonl")
    cfg_path.write_text(text)
    return cfg_path


def test_workflow_reports_progress(toy):
    events = []
    cfg = load_config(toy)
    run_steps(cfg, list(STEP_IDS), Progress(on_event=events.append))
    starts = {e["step"]: e for e in events if e["type"] == "start"}
    ticks = {}
    for e in events:
        if e["type"] == "tick":
            ticks[e["step"]] = ticks.get(e["step"], 0) + 1
    assert list(starts) == list(STEP_IDS)
    for step in ("keys", "probe", "run", "score"):
        assert starts[step]["total"] == 3 and ticks[step] == 3
    assert ticks["counterfactual"] >= 1  # one tick per counterfactual answer
    assert {e["step"] for e in events if e["type"] == "finish"} == set(STEP_IDS)
    assert (cfg.run_dir / "report.html").exists()
    # a second run finds everything done: totals stay, nothing new ticks
    events.clear()
    run_steps(cfg, ["keys", "run", "score"], Progress(on_event=events.append))
    assert [e["done"] for e in events if e["type"] == "start"] == [3, 3, 3]
    assert not [e for e in events if e["type"] == "tick"]


def test_cancel_stops_between_items(toy):
    calls = {"n": 0}

    def cancel_after_first():
        calls["n"] += 1
        return calls["n"] > 1

    with pytest.raises(Cancelled):
        run_steps(load_config(toy), ["keys", "probe"], Progress(cancel_requested=cancel_after_first))


def test_setup_helpers(toy):
    cfg = load_config(toy)
    qs = question_list(cfg)
    assert [q["qid"] for q in qs if q["scorable"]] == ["q1", "q2", "q3"]
    assert [(q["qid"], q["scorable"], q["set"]) for q in qs if not q["scorable"]] == [("q9", False, "test")]
    assert all(c["ok"] for c in readiness(cfg))
    found = discover_configs([toy.parent])
    assert found[0]["name"] == "toy" and found[0]["n_questions"] == 3 and found[0]["ready"]
    est = estimate_calls(cfg, ["q1", "q2"], ["counterfactual"])
    assert est["questions"] == 2 and est["reader_calls_max"] > est["questions"] * 2
    assert safe_name("my run / v2!") == "my-run-v2"


def test_create_run_is_self_contained(toy):
    cfg, path = create_run(toy, ["q2", "q1"], "first", ["keys"])
    assert cfg.name == "first" and path.parent == cfg.run_dir
    lines = cfg.path(cfg.dataset).read_text().splitlines()
    assert [json.loads(line)["qid"] for line in lines] == ["q1", "q2"]  # dataset order
    assert cfg.key_path.name == "first.json"  # every run has its own answer key
    assert read_json(cfg.run_dir / "ui_run.json")["qids"] == ["q1", "q2"]
    cfg2, _ = create_run(toy, ["q3"], "first", ["keys"])
    assert cfg2.name == "first_2"
    with pytest.raises(ValueError):
        create_run(toy, ["q9"], "nothing", ["keys"])


def test_explain_gives_fixes():
    assert "API key" in explain(RuntimeError("401 Unauthorized"))
    assert "ollama pull" in explain(RuntimeError("404 from http://localhost:11434/v1 for model 'x'"))
    assert "Start it" in explain(RuntimeError("ConnectError: all connection attempts failed"))
    cohere = "429 from https://api.cohere.ai/compatibility/v1: You are using a Trial key, which is limited to 1000 API calls / month."
    assert "used up its quota" in explain(
        RuntimeError(cohere), Path("runs/x")
    ) and "ragplumber report runs/x" in explain(RuntimeError(cohere), Path("runs/x"))
    assert "Wait a minute" in explain(
        RuntimeError("429 Too Many Requests")
    )  # a plain rate limit still says wait


@pytest.fixture
def server(toy):
    srv = make_server([toy.parent], port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://localhost:{srv.server_address[1]}", toy
    srv.shutdown()
    srv.server_close()


def test_server_end_to_end(server):
    base, toy = server
    c = httpx.Client(base_url=base, timeout=10)
    page = c.get("/")
    assert page.status_code == 200 and "Choose questions to run" in page.text
    configs = c.get("/api/configs").json()
    path = configs[0]["path"]
    setup = c.get("/api/setup", params={"config": path}).json()
    assert sum(q["scorable"] for q in setup["questions"]) == 3
    est = c.post("/api/estimate", json={"config": path, "qids": ["q1"], "steps": []}).json()
    assert est["questions"] == 1
    bad = c.post("/api/runs", json={"config": path, "qids": ["q9"], "steps": []})
    assert bad.status_code == 400 and "no gold answers" in bad.json()["error"]
    r = c.post(
        "/api/runs",
        json={"config": path, "qids": ["q1", "q2", "q3"], "name": "ui test", "steps": ["counterfactual"]},
    )
    assert r.status_code == 201
    rid = r.json()["id"]
    assert rid == "ui-test"
    for _ in range(200):
        st = c.get(f"/api/runs/{rid}").json()
        if st["status"] not in ("queued", "running"):
            break
        time.sleep(0.1)
    assert st["status"] == "done", st.get("error")
    states = {s["id"]: s["state"] for s in st["steps"]}
    assert states["judge_check"] == "skipped" and all(
        v == "done" for k, v in states.items() if k != "judge_check"
    )
    assert st["has_report"] and st["n_questions"] == 3
    rep = c.get(f"/runs/{rid}/report.html")
    assert rep.status_code == 200 and "Where gold claims are lost" in rep.text
    assert c.get(f"/runs/{rid}/config.yaml").status_code == 404  # only the report and its figures are served
    assert c.get(f"/runs/{rid}/../../toy.yaml").status_code == 404
    runs = c.get("/api/runs").json()
    assert runs[0]["id"] == rid and runs[0]["status"] == "done" and runs[0]["has_report"]


def test_run_list_agrees_with_the_run_while_it_wraps_up(server, monkeypatch):
    """A finished run is "done" in the list too, even before its thread has saved status.json and exited."""
    base, _ = server
    release, save = threading.Event(), Job._save

    def slow_final_save(self, force=False):
        if self.state["status"] == "done":
            release.wait(30)
        save(self, force)

    monkeypatch.setattr(Job, "_save", slow_final_save)
    c = httpx.Client(base_url=base, timeout=10)
    path = c.get("/api/configs").json()[0]["path"]
    rid = c.post("/api/runs", json={"config": path, "qids": ["q1"], "name": "wrap up", "steps": []}).json()[
        "id"
    ]
    try:
        for _ in range(200):
            if c.get(f"/api/runs/{rid}").json()["status"] not in ("queued", "running"):
                break
            time.sleep(0.1)
        assert c.get(f"/api/runs/{rid}").json()["status"] == "done"
        assert next(r for r in c.get("/api/runs").json() if r["id"] == rid)["status"] == "done"
    finally:
        release.set()


def test_server_refuses_other_origins_and_unknown_configs(server):
    base, toy = server
    c = httpx.Client(base_url=base, timeout=10)
    assert c.get("/api/configs", headers={"Host": "evil.example"}).status_code == 403
    assert (
        c.post("/api/estimate", content="config=x", headers={"Content-Type": "text/plain"}).status_code == 415
    )
    assert c.get("/api/setup", params={"config": "/etc/passwd"}).status_code == 404
    assert c.post("/api/runs", json={"config": str(toy), "qids": []}).status_code == 400
