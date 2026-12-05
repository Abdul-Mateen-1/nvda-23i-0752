import hashlib
import json
import os
import socket
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
import uvicorn
from fastapi.testclient import TestClient

from src.api import create_app
from src.data import read_bars, sha256
from src.mock_market import MockMarket
from src.replay_contract import EVIDENCE_KEYS, PREDICTION_KEYS, Settings, data_hash, parse_utc

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "evidence/training/initial/model_manifest.json"
DATASET = ROOT / "data/changed.csv"
ROLL, TOKEN, SESSION = "00123", "local-test-only", "mock-replay"


def wait_for(predicate, timeout=12):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        result = predicate()
        if result:
            return result
        time.sleep(0.04)
    pytest.fail("Timed out waiting for autonomous replay state")


@contextmanager
def serve(app):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", timeout_graceful_shutdown=1)
        )
        listener.listen()
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        assert wait_for(lambda: server.started)
        try:
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            thread.join(12)
            assert not thread.is_alive()


def settings(path, url, mode="replay", manifest=MANIFEST, limit=120):
    return Settings(ROLL, mode, DATASET, path, manifest, url, TOKEN, SESSION, 0.08, limit)


def rows(path, query):
    with sqlite3.connect(path / "replay.sqlite") as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(query)]


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_offline_home_shows_instructor_setup(tmp_path):
    with TestClient(create_app(settings(tmp_path, "", mode="offline"))) as app:
        page = app.get("/")
        assert page.status_code == 200
        assert "Instructor API URL" in page.text
        assert "<button disabled>Start replay</button>" in page.text
        assert app.post("/setup", json={"url": "https://example.com", "key": "unused"}).status_code == 404


def test_web_setup_starts_replay_and_persists_url(tmp_path, monkeypatch):
    bars, _ = read_bars(DATASET)
    mock = MockMarket(bars, TOKEN, ROLL, SESSION, interval=0.08)
    key = "mock-setup-key-for-tests-only"
    with serve(mock.app) as url:
        for name, value in {
            "DATA_MODE": "replay", "MARKET_API_URL": "", "ROLL_NO": ROLL,
            "MARKET_API_TOKEN": TOKEN, "SESSION_ID": SESSION, "POLL_SECONDS": "0.08",
            "EVIDENCE_PATH": str(tmp_path), "DATASET_PATH": str(DATASET),
            "MODEL_MANIFEST_PATH": str(MANIFEST), "REPLAY_SETUP_KEY": key,
            "REPLAY_SETUP_ORIGIN": url,
        }.items():
            monkeypatch.setenv(name, value)
        with TestClient(create_app()) as app:
            assert "Instructor API URL" in app.get("/").text
            assert app.post("/setup", json={"url": url, "key": "wrong"}).status_code == 403
            assert app.post("/setup", json={"url": "https://other.example", "key": key}).status_code == 400
            assert app.post("/setup", json={"url": url, "key": key}).status_code == 204
            wait_for(lambda: app.get("/agent/status").json()["state"] == "WAITING")
            mock.release("web-setup", len(bars) - 4)
            wait_for(lambda: "web-setup" in mock.predictions)
            assert app.post("/setup", json={"url": url, "key": key}).status_code == 409
        with TestClient(create_app()) as app:
            assert "Replay is configured" in app.get("/").text
            wait_for(lambda: app.get("/agent/status").json()["last_receipt_id"])


def test_autonomous_http_replay_with_restart(tmp_path):
    bars, _ = read_bars(DATASET)
    base = len(bars) - 4
    mock = MockMarket(bars, TOKEN, ROLL, SESSION, interval=0.08)
    mock.faults.update(normal=[503, 429], lost=["lost_response"])
    mock.evidence_faults = [503]
    state = tmp_path / "agent"
    with serve(mock.app) as url:
        config = settings(state, url)
        with TestClient(create_app(config)) as app:
            assert app.get("/health").json() == {"status": "ok", "roll_no": ROLL}
            assert app.get("/ready").status_code == 200
            assert app.get("/prediction/latest").status_code == 404
            wait_for(lambda: app.get("/agent/status").json()["state"] == "WAITING")
            assert not mock.predictions
            mock.release("normal", base)
            wait_for(lambda: app.get("/agent/status").json()["last_receipt_id"])
            first = json.loads(mock.predictions["normal"][0])
            assert set(first) == PREDICTION_KEYS and first["status"] == "PREDICTED"
            assert (first["roll_no"], first["as_of"], first["target_date"]) == (
                ROLL, bars[base]["date"], bars[base + 1]["date"]
            )
            assert first["data_sha256"] == data_hash(bars[base - 119:base + 1])
            manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
            assert first["model_sha256"] == sha256(MANIFEST.parent / manifest["model_path"])
            assert app.get("/prediction/latest").json() == first
            time.sleep(0.25)
            assert len(mock.predictions) == 1

            mock.invalid_dates = {bars[base + 1]["date"]}
            mock.release("invalid", base + 1)
            wait_for(lambda: "invalid" in mock.predictions)
            abstention = json.loads(mock.predictions["invalid"][0])
            assert abstention["status"] == "ABSTAINED" and abstention["reason_code"] == "INVALID_DATA"
            assert abstention["probability_up"] is abstention["direction"] is None
            assert not rows(state, "SELECT * FROM outcomes")

            mock.invalid_dates.clear()
            mock.release("lost", base + 2)
            wait_for(lambda: "lost" in mock.predictions)
            wait_for(lambda: rows(state, """
                SELECT * FROM attempts WHERE kind='prediction' AND key='lost' AND error='TRANSPORT_ERROR'
            """))
            mock.phase = "CLOSED"

        with TestClient(create_app(config)) as app:
            wait_for(lambda: app.get("/agent/status").json()["last_receipt_id"] == mock.predictions["lost"][1]["receipt_id"])
            assert len(mock.predictions) == 3
            before_final = rows(state, "SELECT * FROM outcomes")
            assert [item["event"] for item in before_final] == ["normal"]
            assert before_final[0]["actual_up"] == int(bars[base + 1]["close"] > bars[base]["close"])
            mock.finish(base + 3)
            wait_for(lambda: app.get("/agent/status").json()["state"] == "FINISHED")
            wait_for(lambda: len(rows(state, "SELECT * FROM outcomes")) == 2)
            wait_for(lambda: not rows(state, "SELECT * FROM traces WHERE queued=1 AND receipt IS NULL"))
            poll_count = mock.calls.count(("GET", "/v1/session"))
            time.sleep(0.25)
            assert mock.calls.count(("GET", "/v1/session")) == poll_count
            metrics = app.get("/metrics")
            assert metrics.status_code == 200
            assert 'nvda_predictions_total{status="PREDICTED"} 2.0' in metrics.text
            assert 'nvda_predictions_total{status="ABSTAINED"} 1.0' in metrics.text
            assert "nvda_data_validation_failures_total 1.0" in metrics.text
            assert "nvda_submission_failures_total 3.0" in metrics.text
            assert "nvda_prediction_latency_seconds_count 3.0" in metrics.text
            assert 'nvda_model_retrains_total{outcome="failed"} 0.0' in metrics.text
            assert "nvda_drift_detected" in metrics.text

    attempts = records(state / "predictions.jsonl")
    normal = [a for a in attempts if a["event_id"] == "normal"]
    assert [a["http_status"] for a in normal] == [503, 429, 201]
    assert all(parse_utc(second["timestamp_utc"]) - parse_utc(first["timestamp_utc"]) >= 1
               for first, second in zip(normal, normal[1:]))
    lost = [a for a in attempts if a["event_id"] == "lost"]
    assert [a["http_status"] for a in lost] == [None, 200]
    assert lost[0]["payload"] == lost[1]["payload"] == json.loads(mock.predictions["lost"][0])
    assert lost[1]["receipt"] == mock.predictions["lost"][1]
    assert {a["receipt"]["receipt_id"] for a in attempts if a["receipt"]} == {
        receipt["receipt_id"] for _, receipt in mock.predictions.values()
    }
    archive = rows(state, "SELECT event,raw FROM snapshots ORDER BY id")
    by_event = {row["event"]: json.loads(row["raw"]) for row in archive}
    assert by_event["invalid"]["bars"][-1]["close"] is None
    assert by_event[None]["as_of"] == bars[base + 3]["date"]
    assert [row["event"] for row in archive] == ["normal", "invalid", "lost", None]
    evidence = [json.loads(raw) for raw, _ in mock.evidence.values()]
    assert all(set(item) == EVIDENCE_KEYS for item in evidence)
    assert {item["event_id"] for item in evidence if item["action"] == "DRIFT_CHECK"} == {
        "normal", "invalid", "lost"
    }
    assert any(item["action"] == "VALIDATE" and item["event_id"] == "invalid" for item in evidence)
    receipts = records(state / "agent_receipts.jsonl")
    assert [r["http_status"] for r in receipts].count(503) == 1
    assert all(r["receipt"] == mock.evidence[r["payload"]["evidence_id"]][1] for r in receipts if r["receipt"])
    assert not any(TOKEN in file.read_text(encoding="utf-8") for file in state.glob("*.jsonl"))
    if output := os.getenv("MOCK_EVIDENCE_OUTPUT"):
        target = Path(output)
        target.mkdir(parents=True, exist_ok=True)
        for file in state.glob("*.jsonl"):
            (target / file.name).write_bytes(file.read_bytes())
        (target / "mock_server.json").write_text(json.dumps({
            "source": "local instructor-contract mock; synthetic faults applied to historical NVDA bars",
            "attempts": mock.attempts,
            "accepted_predictions": [{"payload": json.loads(raw), "receipt": receipt}
                                     for raw, receipt in mock.predictions.values()],
            "accepted_evidence": [{"payload": json.loads(raw), "receipt": receipt}
                                  for raw, receipt in mock.evidence.values()],
            "archived_snapshots": [{"event_id": row["event"], "raw_sha256": hashlib.sha256(row["raw"]).hexdigest(),
                                    "as_of": by_event[row["event"]]["as_of"],
                                    "last_bar": by_event[row["event"]]["bars"][-1]} for row in archive],
        }, indent=2) + "\n", encoding="utf-8")


def test_offline_never_calls_market_and_missing_model_is_unready(tmp_path):
    bars, _ = read_bars(DATASET)
    mock = MockMarket(bars, TOKEN, ROLL, SESSION, interval=0.08)
    with serve(mock.app) as url:
        with TestClient(create_app(settings(tmp_path / "offline", url, "offline"))) as app:
            assert app.get("/ready").status_code == 200
            assert app.get("/agent/status").json()["state"] == "OFFLINE"
            time.sleep(0.2)
            assert mock.calls == []
        with TestClient(create_app(settings(tmp_path / "missing", url, "offline", tmp_path / "missing.json"))) as app:
            assert app.get("/ready").json() == {"ready": False, "model_version": None}
            assert app.get("/ready").status_code == 503


def test_mock_auth_validation_conflict_and_evidence_limit():
    bars, _ = read_bars(DATASET)
    mock = MockMarket(bars, TOKEN, ROLL, SESSION)
    mock.release("active", len(bars) - 2)
    with TestClient(mock.app) as api:
        assert api.get("/v1/session").status_code == 401
        headers = {"Authorization": f"Bearer {TOKEN}"}
        assert api.get("/v1/bars?limit=0", headers=headers).status_code == 422
        assert api.post("/v1/predictions", headers=headers, json={}).status_code == 403
        assert api.post("/v1/agent-events", headers=headers, content=b"x" * 65537).status_code == 413
        payload = {
            "schema_version": "1.0", "roll_no": ROLL, "session_id": SESSION, "event_id": "active",
            "evidence_id": "unique", "timestamp_utc": mock.session_payload()["deadline_utc"],
            "action": "DRIFT_CHECK", "outcome": "CLEAR", "model_version": None, "details": {},
        }
        first = api.post("/v1/agent-events", headers=headers, json=payload)
        assert first.status_code == 201
        again = api.post("/v1/agent-events", headers=headers, json=payload)
        assert again.status_code == 200 and again.json() == first.json()
        payload["outcome"] = "DETECTED"
        assert api.post("/v1/agent-events", headers=headers, json=payload).status_code == 409


def test_canonical_hash_sorts_dates_keys_and_preserves_duplicate_order():
    character = chr(233)
    bars = [{"z": character, "date": "2020-01-03"}, {"z": 2, "date": "2020-01-02"}, {"date": "2020-01-02", "z": 1}]
    expected = '[{"date":"2020-01-02","z":2},{"date":"2020-01-02","z":1},{"date":"2020-01-03","z":"' + character + '"}]'
    assert data_hash(bars) == hashlib.sha256(expected.encode("utf-8")).hexdigest()
    assert data_hash([{"date": "2020-01-02", "close": float("nan")}]) is None


def test_replay_configuration_rejects_missing_credentials(monkeypatch):
    monkeypatch.setenv("DATA_MODE", "replay")
    monkeypatch.delenv("MARKET_API_TOKEN", raising=False)
    with pytest.raises(ValueError, match="MARKET_API_TOKEN"):
        Settings.from_env()

def export_lifecycle(state, mock, scenario):
    import shutil

    output = os.getenv("LIFECYCLE_EVIDENCE_OUTPUT")
    if not output:
        return
    target = Path(output) / scenario
    target.mkdir(parents=True, exist_ok=True)
    for name in ("agent_events.jsonl", "agent_receipts.jsonl", "predictions.jsonl"):
        shutil.copyfile(state / name, target / name)
    accepted = [{"payload": json.loads(raw), "receipt": receipt} for raw, receipt in mock.predictions.values()]
    jobs = rows(state, "SELECT * FROM retrain_jobs")
    for job in jobs:
        if not job["attempt_path"]:
            continue
        attempt = Path(job["attempt_path"])
        stored = target / "artifact"
        stored.mkdir(exist_ok=True)
        for name in ("model_manifest.json", "result.json", "model.joblib", "snapshot.csv.dvc", "snapshot.csv"):
            if (attempt / name).is_file():
                shutil.copyfile(attempt / name, stored / name)
    (target / "observed.json").write_text(json.dumps({
        "scenario": scenario, "accepted_predictions": accepted,
        "jobs": [{key: job[key] for key in ("id", "event", "trigger", "signal", "as_of", "state", "checked_day")}
                 for job in jobs],
    }, indent=2) + "\n", encoding="utf-8")


def test_real_drift_waits_then_promotes_while_predictions_continue(tmp_path):
    import shutil
    import subprocess
    import sys

    bars, _ = read_bars(DATASET)
    state = tmp_path / "promotion"
    mock = MockMarket(bars, TOKEN, ROLL, SESSION, interval=0.08)
    initial = json.loads(MANIFEST.read_text(encoding="utf-8"))
    with serve(mock.app) as url, TestClient(create_app(settings(state, url, limit=750))) as app:
        wait_for(lambda: app.get("/agent/status").json()["state"] == "WAITING")
        for index in (970, 971):
            event = f"release-{index}"
            mock.release(event, index)
            wait_for(lambda: event in mock.predictions)
        wait_for(lambda: rows(state, "SELECT * FROM retrain_jobs WHERE state='WAITING'"))
        assert len(rows(state, "SELECT * FROM retrain_jobs")) == 1
        assert 'nvda_retrain_jobs{state="WAITING"} 1.0' in app.get("/metrics").text
    with serve(mock.app) as url, TestClient(create_app(settings(state, url, limit=750))) as app:
        assert len(rows(state, "SELECT * FROM retrain_jobs WHERE state='WAITING'")) == 1
        mock.release("resume", 1000)
        wait_for(lambda: rows(state, "SELECT * FROM retrain_jobs WHERE state='RUNNING'"))
        mock.release("during-train", 1001, window=6)
        wait_for(lambda: "during-train" in mock.predictions, timeout=6)
        during = json.loads(mock.predictions["during-train"][0])
        assert during["model_version"] == initial["model_version"] and during["status"] == "PREDICTED"
        job = wait_for(lambda: rows(state, "SELECT * FROM retrain_jobs WHERE state IN ('PROMOTED','REJECTED','FAILED')"),
                       timeout=90)[0]
        if job["state"] == "FAILED":
            diagnostic = Path(job["attempt_path"]) / "worker-error.log"
            pytest.fail(diagnostic.read_text(errors="replace") if diagnostic.exists() else str(job))
        assert job["state"] == "PROMOTED", job["result"]
        result = json.loads(job["result"])
        model = result["manifest"]
        assert result["run"]["status"] == "FINISHED"
        assert model["quality_gate"]["passed"]
        assert model["trained_through"] < model["quality_gate"]["first_prediction_date"]
        assert app.get("/ready").json()["model_version"] == model["model_version"]
        assert 'nvda_model_retrains_total{outcome="promoted"} 1.0' in app.get("/metrics").text
        mock.release("after-promotion", 1002)
        wait_for(lambda: "after-promotion" in mock.predictions)
        deployed = json.loads(mock.predictions["after-promotion"][0])
        assert deployed["model_version"] == model["model_version"]
        assert deployed["model_sha256"] == model["model_sha256"]
        assert deployed["status"] == "PREDICTED"
        wait_for(lambda: any(json.loads(raw)["action"] == "PROMOTE" for raw, _ in mock.evidence.values()))
        lifecycle = [json.loads(raw) for raw, _ in mock.evidence.values()]
        names = {(item["action"], item["outcome"]) for item in lifecycle}
        assert {("RETRAIN_REQUESTED", "QUEUED"), ("TRAIN", "BLOCKED_INSUFFICIENT_LABELS"),
                ("TRAIN", "STARTED"), ("TRAIN", "SUCCEEDED"), ("QUALITY_CHECK", "PASS"),
                ("PROMOTE", "PROMOTED")} <= names
        triggers = [item for item in lifecycle if item["evidence_id"] == model["trigger_evidence_id"]]
        assert len(triggers) == 1 and triggers[0]["action"] == "DRIFT_CHECK"
        mock.finish(1003)
        wait_for(lambda: app.get("/agent/status").json()["state"] == "FINISHED")
    with serve(mock.app) as url, TestClient(create_app(settings(state, url, limit=750))) as app:
        assert app.get("/ready").json()["model_version"] == model["model_version"]
    attempt = Path(job["attempt_path"])
    recovered = tmp_path / "restore-dvc"
    recovered.mkdir()
    cache_root = attempt.parents[1] / ".dvc"
    shutil.copytree(cache_root / "cache", recovered / ".dvc/cache")
    shutil.copyfile(cache_root / "config", recovered / ".dvc/config")
    shutil.copyfile(attempt / "snapshot.csv.dvc", recovered / "snapshot.csv.dvc")
    subprocess.run([sys.executable, "-m", "dvc", "checkout"], cwd=recovered,
                   env={**os.environ, "DVC_NO_ANALYTICS": "true"}, check=True, timeout=45, capture_output=True)
    assert sha256(recovered / "snapshot.csv") == model["dataset_sha256"]
    export_lifecycle(state, mock, "promotion")


@pytest.mark.parametrize("inject_failure", [False, True])
def test_rejection_and_training_failure_retain_incumbent(tmp_path, inject_failure):
    bars, _ = read_bars(DATASET)
    state = tmp_path / "lifecycle"
    mock = MockMarket(bars, TOKEN, ROLL, SESSION, interval=0.08)
    initial = json.loads(MANIFEST.read_text(encoding="utf-8"))

    def synthetic_alert(app):
        agent = app.state.agent
        worker = agent.lifecycle
        if inject_failure:
            real_execute = worker.execute

            async def fail_from_unavailable_incumbent(directory):
                path = directory / "job.json"
                work = json.loads(path.read_text())
                work["incumbent_manifest"] = str(directory / "unavailable-incumbent.json")
                path.write_text(json.dumps(work), encoding="utf-8")
                await real_execute(directory)
            worker.execute = fail_from_unavailable_incumbent
        day = bars[1050]["date"]
        with agent.store.db:
            for event in ("synthetic-1", "synthetic-2"):
                trigger = agent.store.trace(event, "DRIFT_CHECK", "DETECTED", agent.version,
                                            {"test_fixture": "synthetic feature alert"}, send=True)
                worker.observe(event, day, None, trigger, agent.version, {"feature": True}, {})

    with serve(mock.app) as url:
        student = create_app(settings(state, url, limit=750))
        with TestClient(student) as app:
            for index, event in ((1049, "synthetic-1"), (1050, "synthetic-2")):
                mock.release(event, index)
                wait_for(lambda: event in mock.predictions)
            app.portal.call(synthetic_alert, student)
            job = wait_for(lambda: rows(state, "SELECT * FROM retrain_jobs WHERE state IN ('REJECTED','FAILED','PROMOTED')"),
                           timeout=90)[0]
            assert job["state"] == ("FAILED" if inject_failure else "REJECTED"), job["result"]
            assert app.get("/ready").json()["model_version"] == initial["model_version"]
            if not inject_failure:
                result = json.loads(job["result"])
                assert result["run"]["status"] == "FINISHED"
                assert not result["manifest"]["quality_gate"]["passed"]
            else:
                assert (Path(job["attempt_path"]) / "worker-error.log").is_file()
            wait_for(lambda: any(json.loads(raw)["action"] == "REJECT" for raw, _ in mock.evidence.values()))
    export_lifecycle(state, mock, "synthetic-failure" if inject_failure else "synthetic-trigger-rejection")


def test_fixed_reference_and_matured_signals():
    import numpy as np
    import pandas as pd

    from src.drift import FEATURE_COLUMNS, distribution_reference, feature_drift, matured_signals

    reference = distribution_reference(pd.DataFrame({key: np.tile(np.arange(20), 10) for key in FEATURE_COLUMNS}))
    stable = pd.DataFrame({key: np.arange(20) for key in FEATURE_COLUMNS})
    assert feature_drift(stable, reference)[:2] == (False, False)
    shifted = stable.copy()
    shifted["return_1"] += 100
    assert feature_drift(shifted, reference)[:2] == (True, False)
    shifted["relative_volume_10"] += 100
    assert feature_drift(shifted, reference)[:2] == (True, True)
    rows = [{"actual_up": 0, "probability_up": 0.9, "baseline_up": 0.1, "target_date": str(i)}
            for i in range(30)]
    assert matured_signals(rows[:29])[:2] == (None, None)
    assert matured_signals(rows)[:2] == (True, True)
    for row in rows:
        row["probability_up"] = 0.1
    assert matured_signals(rows)[:2] == (False, False)


def test_matured_degradation_and_bias_share_a_job_without_duplicate_observations(tmp_path):
    from src.replay_agent import ReplayAgent
    from src.replay_store import Store

    config = settings(tmp_path, "http://127.0.0.1")
    store = Store(config)
    worker = ReplayAgent(config, store).lifecycle
    try:
        with store.db:
            for event, day in (("a", "2018-01-01"), ("b", "2018-01-01"), ("c", "2018-01-02"),
                               ("d", "2018-01-03")):
                trace = store.trace(event, "DRIFT_CHECK", "DETECTED", "v1", {}, send=True)
                worker.observe(event, day, "digest", trace, "v1",
                               {"degradation": True, "bias": True}, {"last_target": day})
                assert len(worker.pending()) == (0 if event in {"a", "b"} else 1)
        assert worker.pending()[0]["signal"] == "degradation,bias"
    finally:
        store.close()
