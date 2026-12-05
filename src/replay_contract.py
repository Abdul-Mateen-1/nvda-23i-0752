"""Shared wire format and strict replay configuration."""

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

ACTIONS = frozenset("FETCH VALIDATE DRIFT_CHECK RETRAIN_REQUESTED TRAIN QUALITY_CHECK PROMOTE REJECT PREDICT SUBMIT ABSTAIN ERROR".split())
ABSTENTIONS = frozenset("INVALID_DATA INSUFFICIENT_DATA MODEL_UNAVAILABLE DRIFT_UNSAFE".split())
TRANSIENT = {429, 503}
PREDICTION_KEYS = frozenset(
    "schema_version roll_no session_id event_id symbol as_of target_date status direction probability_up "
    "model_version model_sha256 trained_through data_sha256 drift_detected reason_code".split()
)
EVIDENCE_KEYS = frozenset(
    "schema_version roll_no session_id event_id evidence_id timestamp_utc action outcome model_version details".split()
)


def now():
    return datetime.now(timezone.utc).timestamp()


def utc(timestamp=None):
    return datetime.fromtimestamp(now() if timestamp is None else timestamp, timezone.utc).isoformat().replace("+00:00", "Z")


def parse_utc(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)", value
    ):
        raise ValueError("expected UTC timestamp")
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def valid_date(value):
    return isinstance(value, str) and date.fromisoformat(value).isoformat() == value


def wire_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def data_hash(bars):
    if not isinstance(bars, list):
        return None
    # Undatable malformed elements sort first, preserving their received order.
    def key(bar):
        day = bar.get("date") if isinstance(bar, dict) else None
        return day if isinstance(day, str) else ""
    try:
        return hashlib.sha256(wire_json(sorted(bars, key=key)).encode()).hexdigest()
    except (TypeError, ValueError, UnicodeError):
        return None


def receipt_ok(value):
    if not isinstance(value, dict) or value.get("status") != "ACCEPTED":
        return False
    if not isinstance(value.get("receipt_id"), str) or not value["receipt_id"]:
        return False
    try:
        parse_utc(value.get("accepted_at"))
    except ValueError:
        return False
    return True


def positive_interval(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


@dataclass(frozen=True)
class Settings:
    roll: str
    mode: str
    dataset: Path
    evidence: Path
    manifest: Path
    url: str
    token: str
    session: str
    poll: float
    limit: int
    evidence_cutoff: float | None = None

    @classmethod
    def from_env(cls, *, mode=None, market_url=None):
        mode = mode or os.getenv("DATA_MODE", "offline")
        if mode not in {"offline", "replay"}:
            raise ValueError("DATA_MODE must be offline or replay")
        roll, url, token, session = (
            os.getenv(key, "") for key in ("ROLL_NO", "MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID")
        )
        if market_url is not None:
            url = market_url
        if mode == "replay":
            if not all((roll, url, token, session)):
                raise ValueError("Replay requires ROLL_NO, MARKET_API_URL, MARKET_API_TOKEN and SESSION_ID")
            parsed = urlsplit(url)
            local = parsed.hostname in {"127.0.0.1", "::1", "localhost"}
            if (
                not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment
                or (parsed.scheme != "https" and not (local and parsed.scheme == "http"))
                or parsed.path.rstrip("/").endswith("/v1")
            ):
                raise ValueError("MARKET_API_URL must be a base HTTPS URL or an HTTP loopback mock")
        poll = float(os.getenv("POLL_SECONDS", "5"))
        limit = int(os.getenv("BARS_LIMIT", "750"))
        if not positive_interval(poll) or not 1 <= limit <= 1500:
            raise ValueError("Invalid POLL_SECONDS or BARS_LIMIT")
        cutoff = os.getenv("EVIDENCE_DEADLINE_UTC")
        return cls(
            roll, mode, Path(os.getenv("DATASET_PATH", "data/changed.csv")),
            Path(os.getenv("EVIDENCE_PATH", "evidence/runtime")),
            Path(os.getenv("MODEL_MANIFEST_PATH", "evidence/training/changed/model_manifest.json")),
            url.rstrip("/"), token, session, poll, limit, parse_utc(cutoff) if cutoff else None,
        )
