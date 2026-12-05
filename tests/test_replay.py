import hashlib
import json
import os
import socket
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pytest
import uvicorn
from fastapi.testclient import TestClient

from src.api import create_app
from src.data import read_bars, sha256
from src.mock_market import MockMarket
from src.replay_agent import drift_check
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


def settings(path, url, mode="replay", manifest=MANIFEST):
    return Settings(ROLL, mode, DATASET, path, manifest, url, TOKEN, SESSION, 0.08, 120)


def rows(path, query):
    with sqlite3.connect(path / "replay.sqlite") as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(query)]


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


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


def test_drift_has_clear_detected_and_unsafe_paths():
    features = ["return_1", "volatility_10", "relative_volume_10"]
    frame = pd.DataFrame({key: [0] * 80 for key in features})
    assert drift_check(frame)[:2] == (False, "CLEAR")
    assert drift_check(frame.iloc[:30])[:2] == (False, "INSUFFICIENT_WINDOW")
    frame.loc[60:, "return_1"] = 1
    assert drift_check(frame)[:2] == (True, "DETECTED")
    frame.loc[60:, "relative_volume_10"] = 1
    assert drift_check(frame)[:2] == (True, "UNSAFE")


def test_replay_configuration_rejects_missing_credentials(monkeypatch):
    monkeypatch.setenv("DATA_MODE", "replay")
    monkeypatch.delenv("MARKET_API_TOKEN", raising=False)
    with pytest.raises(ValueError, match="MARKET_API_TOKEN"):
        Settings.from_env()
