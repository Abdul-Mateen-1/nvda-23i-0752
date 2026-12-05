"""Deadline-aware polling, inference and independent evidence delivery."""

import asyncio
import json
import math
import time
from email.utils import parsedate_to_datetime

import httpx

from src.data import read_bars, validate_bars
from src.drift import feature_drift
from src.features import FEATURES, feature_frame
from src.lifecycle import Lifecycle
from src.replay_contract import (
    TRANSIENT, data_hash, now, parse_utc, positive_interval, receipt_ok, valid_date,
)
from src.train import predict_up

HTTP_TIMEOUT = 4.0


def inspect_snapshot(bars, day):
    """Quarantine suspect dates for settlement while rejecting the whole forecast input."""
    dated = {}
    if isinstance(bars, list):
        for bar in bars:
            try:
                key = bar["date"]
                if not valid_date(key) or key > day:
                    continue
            except (KeyError, TypeError, ValueError):
                continue
            if key in dated:
                dated[key] = None
                continue
            try:
                validate_bars([bar])
                dated[key] = bar
            except ValueError:
                dated[key] = None
    try:
        if not isinstance(bars, list) or not 1 <= len(bars) <= 1500:
            raise ValueError("bars must contain 1–1500 rows")
        validate_bars(bars)
        if bars[-1]["date"] != day:
            raise ValueError("latest bar does not match as_of")
    except ValueError as exc:
        # Unidentifiable or unordered input cannot establish trustworthy transitions.
        if not dated:
            dated[day] = None
        if day not in dated:
            dated[day] = None
        return dated, type(exc).__name__ + ": " + str(exc)[:180]
    return dated, None


def evaluate(history, serving, day):
    if not history or history[-1]["date"] != day:
        return "INSUFFICIENT_DATA", None, None, False, {}, None
    frame = feature_frame(history)
    eligible = serving is not None and serving[0]["trained_through"] <= day
    detected, unsafe, details = feature_drift(frame, serving[2] if eligible else {})
    latest = frame.iloc[[-1]]
    baseline = latest["baseline_up"].iloc[0]
    baseline = float(baseline) if math.isfinite(baseline) else None
    if latest[list(FEATURES)].isna().any(axis=None):
        reason, probability = "INSUFFICIENT_DATA", None
    elif not eligible:
        reason, probability = "MODEL_UNAVAILABLE", None
    elif unsafe:
        reason, probability = "DRIFT_UNSAFE", None
    else:
        try:
            probability = float(predict_up(serving[1], latest)[0])
        except (ValueError, TypeError, AttributeError, IndexError):
            probability = math.nan
        if math.isfinite(probability) and 0 <= probability <= 1:
            reason = "OK"
        else:
            reason, probability = "MODEL_UNAVAILABLE", None
    return reason, probability, detected, unsafe, details, baseline


class ReplayAgent:
    def __init__(self, settings, store, *, drift_observer=None):
        self.settings = settings
        self.store = store
        self.serving = None
        self.offline_ready = settings.mode == "replay"
        self.drift_observer = drift_observer
        self.clock_offset = 0
        self.poll = settings.poll
        self.verified = False
        self.auth_failed = False
        self.lifecycle = Lifecycle(self)

    @property
    def version(self):
        return self.serving[0]["model_version"] if self.serving else None

    async def prepare(self):
        self.serving = await self.lifecycle.restore()
        if self.settings.mode == "offline":
            try:
                bars, _ = await asyncio.to_thread(read_bars, self.settings.dataset)
                self.offline_ready = bool(bars)
            except (ValueError, OSError) as exc:
                with self.store.db:
                    self.store.trace(None, "VALIDATE", "FAILED", self.version, {"error_type": type(exc).__name__})
        with self.store.db:
            if self.settings.mode == "offline":
                self.store.put("phase", "OFFLINE")

    def client(self):
        return httpx.AsyncClient(
            base_url=self.settings.url, headers={"Authorization": f"Bearer {self.settings.token}"},
            timeout=HTTP_TIMEOUT, trust_env=False,
        )

    def server_now(self):
        return now() + self.clock_offset

    def observe_clock(self, response):
        try:
            offset = parsedate_to_datetime(response.headers["Date"]).timestamp() - now()
            # HTTP Date is second-granular. Ignore normal rounding skew.
            self.clock_offset = offset if abs(offset) > 2 else 0
        except (KeyError, ValueError, TypeError, OverflowError):
            pass

    def delay(self, response):
        value = response.headers.get("Retry-After", "") if response is not None else ""
        try:
            delay = float(value)
        except ValueError:
            try:
                delay = parsedate_to_datetime(value).timestamp() - self.server_now()
            except (ValueError, TypeError, OverflowError):
                return min(self.poll, 1.0)
        return max(0.05, delay) if math.isfinite(delay) else min(self.poll, 1.0)

    async def get(self, client, path, *, deadline=None, **kwargs):
        budget = HTTP_TIMEOUT if deadline is None else min(HTTP_TIMEOUT, deadline - self.server_now())
        if budget <= 0:
            return None, None
        try:
            async with asyncio.timeout(budget):
                response = await client.get(path, **kwargs)
        except (TimeoutError, httpx.RequestError):
            return None, None
        if path == "/v1/session":
            self.observe_clock(response)
        if response.status_code != 200:
            if response.status_code in {401, 403}:
                self.auth_failed = True
                with self.store.db:
                    self.store.put("phase", "AUTH_ERROR")
            return response, None
        try:
            data = response.json()
            return response, data if isinstance(data, dict) else None
        except (ValueError, UnicodeError):
            return response, None

    def session(self, data):
        if (
            data.get("session_id") != self.settings.session or data.get("symbol") != "NVDA"
            or data.get("mode") != "REPLAY"
        ):
            raise ValueError("SESSION_IDENTITY")
        phase = data["phase"]
        if phase not in {"WAITING", "OPEN", "CLOSED", "FINISHED"}:
            raise ValueError("SESSION_PHASE")
        day, target, event, deadline = (data[key] for key in ("as_of", "next_session", "event_id", "deadline_utc"))
        if phase in {"OPEN", "CLOSED"}:
            if not isinstance(event, str) or not event or not valid_date(day) or not valid_date(target) or target <= day:
                raise ValueError("SESSION_EVENT")
            deadline = parse_utc(deadline)
        elif phase == "FINISHED":
            if not valid_date(day) or any(value is not None for value in (target, event, deadline)):
                raise ValueError("FINISHED_IDENTITY")
        elif any(value is not None for value in (day, target, event, deadline)):
            raise ValueError("WAITING_IDENTITY")
        poll = data.get("poll_seconds")
        self.poll = poll if positive_interval(poll) else self.settings.poll
        cutoff = data.get("evidence_deadline_utc")
        with self.store.db:
            self.store.put("phase", phase)
            if event:
                self.store.put("last_event_id", event)
            if cutoff is not None:
                self.store.put("evidence_cutoff", parse_utc(cutoff))
            elif phase == "FINISHED" and self.store.get("evidence_cutoff") is None:
                self.store.put("evidence_cutoff", self.settings.evidence_cutoff or self.server_now() + 600)
        self.verified = True
        return phase, day, target, event, deadline

    async def snapshot(self, client, day, event, deadline):
        key = f"bars_retry:{event}"
        if self.server_now() < self.store.get(key, 0):
            return None, None
        response, data = await self.get(client, "/v1/bars", deadline=deadline, params={"limit": self.settings.limit})
        if response is not None and response.status_code in TRANSIENT:
            with self.store.db:
                self.store.put(key, self.server_now() + self.delay(response))
        if response is not None and response.status_code == 200:
            snapshot_id = self.store.archive(event, day, response.content)
        else:
            snapshot_id = None
        if data is None:
            with self.store.db:
                self.store.trace(event, "FETCH", "FAILED", self.version, {
                    "snapshot_id": snapshot_id, "http_status": response.status_code if response is not None else None,
                })
            return None, self.delay(response) if response is not None and response.status_code in TRANSIENT else None
        if any(key not in data or data[key] != expected for key, expected in (
            ("session_id", self.settings.session), ("event_id", event), ("as_of", day)
        )):
            with self.store.db:
                self.store.trace(event, "FETCH", "IDENTITY_MISMATCH", self.version, {"snapshot_id": snapshot_id})
            return None, None
        with self.store.db:
            self.store.trace(event, "FETCH", "OK", self.version, {"snapshot_id": snapshot_id})
        return (data.get("bars"), snapshot_id), None

    def apply_snapshot(self, snapshot, day, event):
        bars, snapshot_id = snapshot
        dated, invalid = inspect_snapshot(bars, day)
        digest = data_hash(bars)
        invalid = invalid or ("SNAPSHOT_NOT_CANONICAL" if digest is None else None)
        with self.store.db:
            self.store.reconcile(min(dated) if dated else None, day, dated)
            self.store.put("latest_visible_date", day)
            self.store.trace(event, "VALIDATE", "FAILED" if invalid else "OK", self.version, {
                "snapshot_id": snapshot_id, "data_sha256": digest,
                "bar_count": len(bars) if isinstance(bars, list) else None, "reason": invalid,
            }, send=bool(invalid))
        return digest, invalid

    async def decide(self, client, day, target, event, deadline):
        started = time.monotonic()
        snapshot, retry = await self.snapshot(client, day, event, deadline)
        if snapshot is None:
            return retry
        digest, invalid = self.apply_snapshot(snapshot, day, event)
        self.store.settle()
        serving = self.serving
        version = serving[0]["model_version"] if serving else None
        if invalid:
            reason, probability, feature, unsafe, details, baseline = "INVALID_DATA", None, None, False, {}, None
            degradation, bias, performance = None, None, {}
        else:
            reason, probability, feature, unsafe, details, baseline = await asyncio.to_thread(
                evaluate, self.store.history(day), serving, day
            )
            degradation, bias, performance = self.lifecycle.performance(version)
        signals = {"feature": feature, "degradation": degradation, "bias": bias}
        drift = any(signals.values())
        outcome = ("INVALID_INPUT" if invalid else "UNSAFE" if unsafe else "DETECTED" if drift
                   else "CLEAR" if any(value is not None for value in signals.values()) else "INSUFFICIENT_WINDOW")
        with self.store.db:
            self.store.put("drift_detected", drift)
            if not invalid:
                self.store.put("feature_monitor", details)
                self.store.put("matured_monitor", performance)
            trace_id = self.store.trace(event, "DRIFT_CHECK", outcome, version, {
                "feature": details, "matured": performance, "signals": signals,
            }, send=True)
            if not invalid:
                self.lifecycle.observe(event, day, digest, trace_id, version, signals, performance)
        if self.server_now() >= deadline:
            with self.store.db:
                self.store.trace(event, "ERROR", "PREDICTION_DEADLINE", self.version, {})
            self.store.settle()
            return None
        manifest = serving[0] if serving and serving[0]["trained_through"] <= day else {}
        payload = {
            "schema_version": "1.0", "roll_no": self.settings.roll, "session_id": self.settings.session,
            "event_id": event, "symbol": "NVDA", "as_of": day, "target_date": target,
            "status": "PREDICTED" if reason == "OK" else "ABSTAINED",
            "direction": ("UP" if probability > 0.5 else "DOWN") if probability is not None else None,
            "probability_up": probability, "model_version": manifest.get("model_version"),
            "model_sha256": manifest.get("model_sha256"), "trained_through": manifest.get("trained_through"),
            "data_sha256": digest, "drift_detected": drift, "reason_code": reason,
        }
        self.store.queue_prediction(payload, deadline, time.monotonic() - started, baseline)
        await self.send_prediction(client, self.store.prediction(event), open_event=True)
        if drift and self.drift_observer:
            # The downstream worker owns execution. This callback only enqueues local work.
            asyncio.get_running_loop().call_soon(self.drift_observer, event, trace_id, digest, day, {**details, **performance})
        self.store.settle()
        return None

    async def post(self, client, row, kind, cutoff):
        prediction = kind == "prediction"
        key = row["event"] if prediction else row["wire_key"]
        budget = min(HTTP_TIMEOUT, cutoff - self.server_now()) if cutoff is not None else HTTP_TIMEOUT
        if budget <= 0:
            return
        started = time.monotonic()
        attempt = self.store.begin_attempt(kind, key)
        response = None
        status = receipt = None
        terminal = False
        try:
            async with asyncio.timeout(budget):
                response = await client.post(
                    "/v1/predictions" if prediction else "/v1/agent-events",
                    content=row["payload"].encode(), headers={"Content-Type": "application/json"},
                )
            status = response.status_code
            if status in {200, 201}:
                try:
                    candidate = response.json()
                except (ValueError, UnicodeError):
                    candidate = None
                receipt = candidate if receipt_ok(candidate) else None
                error = None if receipt else "INVALID_RECEIPT"
            else:
                error = f"HTTP_{status}"
                terminal = status not in TRANSIENT
        except (TimeoutError, httpx.RequestError):
            error = "TRANSPORT_ERROR"
        except asyncio.CancelledError:
            self.store.finish_attempt(attempt, kind, key, None, None, "INTERRUPTED_BEFORE_RESPONSE", 0, False)
            raise
        delay = self.delay(response)
        self.store.finish_attempt(attempt, kind, key, status, receipt, error,
                                  self.server_now() + delay, terminal, time.monotonic() - started)

    async def send_prediction(self, client, row, *, open_event, current_deadline=None):
        if row is None or row["receipt"] or row["terminal"]:
            return
        server_now = self.server_now()
        deadline = min(row["deadline"], current_deadline) if current_deadline is not None else row["deadline"]
        if open_event and server_now < deadline:
            if server_now >= row["retry_at"]:
                await self.post(client, row, "prediction", deadline)
            return
        # After close only probe if a prior result may already have accepted the same bytes.
        previous = self.store.one("""
            SELECT 1 FROM attempts WHERE scope=? AND kind='prediction' AND key=? AND (status IS NULL OR error='INVALID_RECEIPT') LIMIT 1
        """, row["event"])
        if row["expired_probe"] or previous is None:
            return
        if server_now < row["retry_at"]:
            return
        await self.post(client, row, "prediction", None)
        updated = self.store.prediction(row["event"])
        if updated["receipt"] or updated["terminal"]:
            with self.store.db:
                self.store.db.execute("UPDATE predictions SET expired_probe=1 WHERE scope=? AND event=?",
                                      (self.store.scope, row["event"]))

    async def poll_loop(self):
        async with self.client() as client:
            while not self.auth_failed:
                try:
                    delay = await self.poll_once(client)
                except (ValueError, KeyError, TypeError) as exc:
                    with self.store.db:
                        self.store.trace(None, "ERROR", "SESSION_CONTRACT", self.version,
                                         {"error_type": type(exc).__name__})
                    delay = self.poll
                if delay is None:
                    return
                await asyncio.sleep(delay)

    async def poll_once(self, client):
        response, raw = await self.get(client, "/v1/session")
        if raw is None:
            with self.store.db:
                self.store.trace(None, "ERROR", "SESSION_POLL_FAILED", self.version, {
                    "http_status": response.status_code if response is not None else None,
                })
                if self.auth_failed:
                    self.store.put("phase", "AUTH_ERROR")
            return max(self.poll, self.delay(response)) if response is not None and response.status_code in TRANSIENT else self.poll
        phase, day, target, event, deadline = self.session(raw)
        if phase == "WAITING":
            return self.poll
        if phase == "OPEN":
            row = self.store.prediction(event)
            if row:
                payload = json.loads(row["payload"])
                if (payload["as_of"], payload["target_date"]) != (day, target):
                    raise ValueError("Event identity changed")
                await self.send_prediction(client, row, open_event=True, current_deadline=deadline)
                self.store.settle()
            elif self.server_now() < deadline:
                await self.decide(client, day, target, event, deadline)
            return self.poll
        if phase == "FINISHED" and not self.store.get("finished_snapshot"):
            snapshot, delay = await self.snapshot(client, day, None, None)
            if snapshot is None:
                cutoff = self.store.get("evidence_cutoff")
                return (max(self.poll, delay or 0) if self.server_now() < cutoff else None)
            digest, invalid = self.apply_snapshot(snapshot, day, None)
            self.store.settle()
            degradation, bias, performance = self.lifecycle.performance(self.version)
            with self.store.db:
                last_event = self.store.get("last_event_id")
                if last_event and not invalid and (degradation is not None or bias is not None):
                    self.store.put("matured_monitor", performance)
                    signals = {"degradation": degradation, "bias": bias}
                    trigger = self.store.trace(last_event, "DRIFT_CHECK",
                                               "DETECTED" if any(signals.values()) else "CLEAR",
                                               self.version, {"matured": performance, "settled_at_finish": True},
                                               send=True)
                    self.lifecycle.observe(last_event, day, digest, trigger, self.version, signals, performance)
                self.store.put("finished_snapshot", True)
        if phase == "FINISHED":
            return None
        return self.poll

    async def recover_receipt(self, client):
        # One ambiguous prior submission per pass keeps recovery bounded.
        row = self.store.one("""
            SELECT p.* FROM predictions p WHERE p.scope=? AND p.receipt IS NULL AND p.terminal=0
            AND p.expired_probe=0 AND p.retry_at<=? AND p.event<>? AND EXISTS (
                SELECT 1 FROM attempts a WHERE a.scope=p.scope AND a.kind='prediction' AND a.key=p.event
                AND (a.status IS NULL OR a.error='INVALID_RECEIPT')
            ) ORDER BY p.deadline LIMIT 1
        """, self.server_now(), self.store.get("last_event_id", "") if self.store.get("phase") == "OPEN" else "")
        if row is not None:
            await self.send_prediction(client, row, open_event=False)
            self.store.settle()

    async def evidence_loop(self):
        async with self.client() as client:
            while True:
                cutoff = self.store.get("evidence_cutoff", self.settings.evidence_cutoff)
                if self.verified and not self.auth_failed and (cutoff is None or self.server_now() < cutoff):
                    if self.store.get("phase") in {"OPEN", "CLOSED", "FINISHED"}:
                        await self.recover_receipt(client)
                    row = self.store.one("""
                        SELECT * FROM traces WHERE scope=? AND queued=1 AND receipt IS NULL
                        AND terminal=0 AND retry_at<=? ORDER BY id LIMIT 1
                    """, self.server_now())
                    if row:
                        await self.post(client, row, "evidence", cutoff)
                        await asyncio.sleep(0)
                        continue
                await asyncio.sleep(0.1)

    async def export_loop(self):
        while True:
            self.store.export()
            await asyncio.sleep(0.2)
