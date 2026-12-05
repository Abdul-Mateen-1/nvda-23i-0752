"""Loopback instructor mock. Historical bars only, with optional fault injection."""

import asyncio
import json
import math
import os
import re
import time
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from src.data import read_bars
from src.replay_contract import (
    ABSTENTIONS, ACTIONS, EVIDENCE_KEYS, PREDICTION_KEYS, data_hash, now, parse_utc, utc, valid_date,
)


def error(status, code):
    return JSONResponse({"error_code": code, "message": code.replace("_", " ").lower()}, status_code=status)


def is_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


class MockMarket:
    def __init__(self, bars, token, roll, session, *, interval=5):
        self.bars = bars
        self.token = token
        self.roll = roll
        self.session_id = session
        self.interval = interval
        self.phase = "WAITING"
        self.index = len(bars) - 5
        self.event = None
        self.deadline = None
        self.evidence_cutoff = None
        self.released = {}
        self.digests = {}
        self.predictions = {}
        self.evidence = {}
        self.attempts = []
        self.calls = []
        self.faults = {}
        self.evidence_faults = []
        self.invalid_dates = set()
        self.app = self.build_app()

    def release(self, event, index, *, window=90):
        self.event = event
        self.index = index
        self.deadline = now() + window
        self.phase = "OPEN"
        self.released[event] = (self.bars[index]["date"], self.bars[index + 1]["date"])

    def finish(self, index):
        self.index = index
        self.phase = "FINISHED"
        self.event = self.deadline = None
        self.evidence_cutoff = now() + 600

    def session_payload(self):
        day = None if self.phase == "WAITING" else self.bars[self.index]["date"]
        target = self.released[self.event][1] if self.event else None
        result = {
            "session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY", "phase": self.phase,
            "event_id": self.event, "as_of": day, "next_session": target,
            "deadline_utc": utc(self.deadline) if self.deadline else None, "poll_seconds": self.interval,
        }
        if self.evidence_cutoff:
            result["evidence_deadline_utc"] = utc(self.evidence_cutoff)
        return result

    def valid_prediction(self, payload):
        p = payload
        if set(p) != PREDICTION_KEYS or p["schema_version"] != "1.0" or p["symbol"] != "NVDA":
            return False
        if type(p["drift_detected"]) is not bool:
            return False
        if (p["as_of"], p["target_date"]) != self.released.get(p["event_id"]):
            return False
        null_digest_allowed = p["status"] == "ABSTAINED" and p["reason_code"] == "INVALID_DATA"
        if not (is_digest(p["data_sha256"]) or (null_digest_allowed and p["data_sha256"] is None)):
            return False
        if p["data_sha256"] not in self.digests.get(p["event_id"], ()):
            return False
        model_fields = (p["model_version"], p["model_sha256"], p["trained_through"])
        if any(value is not None for value in model_fields):
            try:
                if (not isinstance(model_fields[0], str) or not model_fields[0] or not is_digest(model_fields[1])
                    or not valid_date(model_fields[2]) or model_fields[2] > p["as_of"]):
                    return False
            except ValueError:
                return False
        if p["status"] == "ABSTAINED":
            return p["reason_code"] in ABSTENTIONS and p["probability_up"] is None and p["direction"] is None
        probability = p["probability_up"]
        return (
            p["status"] == "PREDICTED" and p["reason_code"] == "OK" and all(model_fields)
            and type(probability) in (int, float) and 0 <= probability <= 1 and math.isfinite(probability)
            and p["direction"] == ("UP" if probability > 0.5 else "DOWN")
        )

    def valid_evidence(self, payload):
        if set(payload) != EVIDENCE_KEYS or payload["schema_version"] != "1.0":
            return False
        try:
            parse_utc(payload["timestamp_utc"])
        except ValueError:
            return False
        return (
            isinstance(payload["evidence_id"], str) and 0 < len(payload["evidence_id"]) <= 128
            and payload["action"] in ACTIONS and isinstance(payload["outcome"], str) and bool(payload["outcome"])
            and isinstance(payload["details"], dict)
            and (payload["model_version"] is None or isinstance(payload["model_version"], str))
        )

    def build_app(self):
        app = FastAPI()

        @app.middleware("http")
        async def authenticate(request, call_next):
            self.calls.append((request.method, request.url.path))
            if request.headers.get("Authorization") != f"Bearer {self.token}":
                return error(401, "INVALID_TOKEN")
            return await call_next(request)

        @app.get("/v1/session")
        async def session():
            return self.session_payload()

        @app.get("/v1/bars")
        async def bars(request: Request):
            try:
                limit = int(request.query_params.get("limit", "750"))
                if not 1 <= limit <= 1500:
                    raise ValueError
            except ValueError:
                return error(422, "INVALID_LIMIT")
            payload = self.session_payload()
            end = self.index + 1
            visible = [dict(bar) for bar in self.bars[max(0, end - limit):end]]
            for bar in visible:
                if bar["date"] in self.invalid_dates:
                    bar["close"] = None
            if self.event:
                self.digests.setdefault(self.event, set()).add(data_hash(visible))
            return Response(json.dumps({
                "session_id": self.session_id, "event_id": payload["event_id"], "as_of": payload["as_of"],
                "bars": visible,
            }), media_type="application/json")

        async def receive(request, prediction):
            raw = await request.body()
            if not prediction and len(raw) > 65536:
                return error(413, "PAYLOAD_TOO_LARGE")
            if request.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return error(422, "INVALID_CONTENT_TYPE")
            try:
                payload = json.loads(raw)
                if not isinstance(payload, dict):
                    raise ValueError
                if payload.get("roll_no") != self.roll or payload.get("session_id") != self.session_id:
                    return error(403, "IDENTITY_MISMATCH")
                event = payload.get("event_id")
                if event is not None and event not in self.released:
                    return error(409, "UNKNOWN_EVENT")
                valid = self.valid_prediction(payload) if prediction else self.valid_evidence(payload)
            except (TypeError, ValueError, KeyError, OverflowError):
                valid = False
            if not valid:
                return error(422, "INVALID_PAYLOAD")
            key = event if prediction else payload["evidence_id"]
            store = self.predictions if prediction else self.evidence
            attempt = {"kind": "prediction" if prediction else "evidence", "payload": payload, "http_status": None}
            self.attempts.append(attempt)
            if key in store:
                original, receipt = store[key]
                attempt["http_status"] = 200 if original == raw else 409
                return JSONResponse(receipt, status_code=200) if original == raw else error(409, "CONFLICTING_DUPLICATE")
            if prediction and (self.phase != "OPEN" or event != self.event or now() >= self.deadline):
                attempt["http_status"] = 409
                return error(409, "EVENT_CLOSED")
            if not prediction and self.evidence_cutoff and now() >= self.evidence_cutoff:
                attempt["http_status"] = 409
                return error(409, "EVIDENCE_CLOSED")
            faults = self.faults.get(key, []) if prediction else self.evidence_faults
            fault = faults.pop(0) if faults else None
            if fault in {429, 503}:
                attempt["http_status"] = fault
                response = error(fault, "RETRY_LATER")
                response.headers["Retry-After"] = "1"
                return response
            receipt = {"receipt_id": uuid4().hex, "accepted_at": utc(), "status": "ACCEPTED"}
            store[key] = raw, receipt
            if fault == "lost_response":
                attempt["fault"] = fault
                await asyncio.sleep(8)
            else:
                attempt["http_status"] = 201
            return JSONResponse(receipt, status_code=201)

        @app.post("/v1/predictions")
        async def predictions(request: Request):
            return await receive(request, True)

        @app.post("/v1/agent-events")
        async def evidence(request: Request):
            return await receive(request, False)

        return app


def standalone():
    """Auto-advance a small replay for local manual inspection."""
    bars_, _ = read_bars(os.getenv("DATASET_PATH", "data/changed.csv"))
    mock = MockMarket(bars_, os.environ["MARKET_API_TOKEN"], os.environ["ROLL_NO"], os.environ["SESSION_ID"])
    start = time.monotonic()
    base = len(bars_) - 4

    @mock.app.middleware("http")
    async def advance(request, call_next):
        step = int((time.monotonic() - start) // 25)
        if 1 <= step <= 3 and mock.event != f"mock-{step}":
            mock.invalid_dates = {bars_[base + 1]["date"]} if step == 2 else set()
            mock.release(f"mock-{step}", base + step - 1, window=25)
        elif step >= 4 and mock.phase != "FINISHED":
            mock.finish(base + 3)
        return await call_next(request)

    return mock.app
