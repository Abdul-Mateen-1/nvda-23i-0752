"""SQLite source of truth for replay and its reconstructible JSONL evidence."""

import json
import sqlite3
from uuid import uuid4

from src.replay_contract import utc, wire_json


class Store:
    def __init__(self, settings):
        self.settings = settings
        self.path = settings.evidence
        self.path.mkdir(parents=True, exist_ok=True)
        self.scope = wire_json([settings.mode, settings.session, settings.roll])
        self.db = sqlite3.connect(self.path / "replay.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS state(
                scope TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY(scope,key));
            CREATE TABLE IF NOT EXISTS snapshots(
                id INTEGER PRIMARY KEY, scope TEXT NOT NULL, event TEXT, as_of TEXT, received TEXT NOT NULL,
                raw BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS bars(
                scope TEXT NOT NULL, day TEXT NOT NULL, bar TEXT, PRIMARY KEY(scope,day));
            CREATE TABLE IF NOT EXISTS predictions(
                scope TEXT NOT NULL, event TEXT NOT NULL, payload TEXT NOT NULL, deadline REAL NOT NULL,
                receipt TEXT, terminal INTEGER NOT NULL DEFAULT 0, retry_at REAL NOT NULL DEFAULT 0,
                expired_probe INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(scope,event));
            CREATE TABLE IF NOT EXISTS traces(
                id INTEGER PRIMARY KEY, scope TEXT NOT NULL, wire_key TEXT NOT NULL UNIQUE,
                payload TEXT NOT NULL, queued INTEGER NOT NULL, retry_at REAL NOT NULL DEFAULT 0,
                receipt TEXT, terminal INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS attempts(
                id INTEGER PRIMARY KEY, scope TEXT NOT NULL, kind TEXT NOT NULL, key TEXT NOT NULL,
                timestamp TEXT NOT NULL, status INTEGER, receipt TEXT, error TEXT, done INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS forecasts_baseline(
                scope TEXT NOT NULL, event TEXT NOT NULL, baseline_up REAL NOT NULL, PRIMARY KEY(scope,event));
            CREATE TABLE IF NOT EXISTS outcomes(
                scope TEXT NOT NULL, event TEXT NOT NULL, target_date TEXT NOT NULL,
                actual_up INTEGER NOT NULL, probability_up REAL NOT NULL, brier REAL NOT NULL,
                PRIMARY KEY(scope,event));
            CREATE TABLE IF NOT EXISTS latencies(
                scope TEXT NOT NULL, event TEXT NOT NULL, seconds REAL NOT NULL, PRIMARY KEY(scope,event));
            CREATE INDEX IF NOT EXISTS attempts_lookup ON attempts(scope,kind,key);
        """)
        with self.db:
            self.db.execute(
                "UPDATE attempts SET done=1,error='INTERRUPTED_BEFORE_RESPONSE' WHERE scope=? AND done=0",
                (self.scope,),
            )
        self.exported = -1

    def one(self, sql, *args):
        return self.db.execute(sql, (self.scope, *args)).fetchone()

    def rows(self, sql, *args):
        return self.db.execute(sql, (self.scope, *args)).fetchall()

    def get(self, key, default=None):
        row = self.one("SELECT value FROM state WHERE scope=? AND key=?", key)
        return json.loads(row["value"]) if row else default

    def put(self, key, value):
        self.db.execute(
            "INSERT INTO state VALUES(?,?,?) ON CONFLICT(scope,key) DO UPDATE SET value=excluded.value WHERE value<>excluded.value",
            (self.scope, key, wire_json(value)),
        )

    def trace(self, event, action, outcome, version, details, *, send=False):
        key = uuid4().hex
        payload = {
            "schema_version": "1.0", "roll_no": self.settings.roll,
            "session_id": self.settings.session, "event_id": event, "evidence_id": key,
            "timestamp_utc": utc(), "action": action, "outcome": outcome,
            "model_version": version, "details": details,
        }
        self.db.execute(
            "INSERT INTO traces(scope,wire_key,payload,queued) VALUES(?,?,?,?)",
            (self.scope, key, wire_json(payload), int(send and self.settings.mode == "replay")),
        )
        self.put("last_action", action)
        return key

    def archive(self, event, day, raw):
        with self.db:
            return self.db.execute(
                "INSERT INTO snapshots(scope,event,as_of,received,raw) VALUES(?,?,?,?,?)",
                (self.scope, event, day, utc(), raw),
            ).lastrowid

    def reconcile(self, covered, as_of, dated):
        # Drop old values inside the covered interval, including omitted and quarantined rows.
        if not covered:
            return
        old = self.rows(
            "SELECT day,bar FROM bars WHERE scope=? AND day BETWEEN ? AND ?", covered, as_of
        )
        removed = [(row["day"], None) for row in old if row["day"] not in dated]
        self.db.executemany(
            "INSERT INTO bars VALUES(?,?,?) ON CONFLICT(scope,day) DO UPDATE SET bar=excluded.bar",
            [(self.scope, day, wire_json(bar) if bar is not None else None)
             for day, bar in list(dated.items()) + removed],
        )

    def history(self, day):
        result = []
        for row in self.rows(
            "SELECT bar FROM bars WHERE scope=? AND day<=? ORDER BY day DESC LIMIT 1500", day
        ):
            if row["bar"] is None:
                break
            result.append(json.loads(row["bar"]))
        return result[::-1]

    def prediction(self, event):
        return self.one("SELECT * FROM predictions WHERE scope=? AND event=?", event)

    def queue_prediction(self, payload, deadline, elapsed, baseline=None):
        with self.db:
            self.db.execute(
                "INSERT INTO predictions(scope,event,payload,deadline) VALUES(?,?,?,?)",
                (self.scope, payload["event_id"], wire_json(payload), deadline),
            )
            self.db.execute(
                "INSERT INTO latencies VALUES(?,?,?)", (self.scope, payload["event_id"], elapsed)
            )
            if baseline is not None:
                self.db.execute("INSERT INTO forecasts_baseline VALUES(?,?,?)",
                                (self.scope, payload["event_id"], baseline))
            predicted = payload["status"] == "PREDICTED"
            self.trace(payload["event_id"], "PREDICT" if predicted else "ABSTAIN",
                       payload["reason_code"], payload["model_version"],
                       {"data_sha256": payload["data_sha256"]})

    def begin_attempt(self, kind, key):
        with self.db:
            return self.db.execute(
                "INSERT INTO attempts(scope,kind,key,timestamp) VALUES(?,?,?,?)",
                (self.scope, kind, key, utc()),
            ).lastrowid

    def finish_attempt(self, attempt, kind, key, status, receipt, error, retry_at, terminal, elapsed=0):
        table, column = ("predictions", "event") if kind == "prediction" else ("traces", "wire_key")
        encoded = wire_json(receipt) if receipt else None
        with self.db:
            self.db.execute(
                "UPDATE attempts SET status=?,receipt=?,error=?,done=1 WHERE id=?",
                (status, encoded, error, attempt),
            )
            self.db.execute(
                f"UPDATE {table} SET receipt=?,retry_at=?,terminal=? WHERE scope=? AND {column}=?",
                (encoded, retry_at, int(terminal), self.scope, key),
            )
            if kind == "prediction":
                self.db.execute("""
                    UPDATE latencies SET seconds=seconds+? WHERE scope=? AND event=? AND NOT EXISTS (
                        SELECT 1 FROM attempts WHERE scope=? AND kind='prediction' AND key=? AND id<?
                    )
                """, (elapsed, self.scope, key, self.scope, key, attempt))
                if receipt:
                    self.put("last_receipt_id", receipt["receipt_id"])
                payload = json.loads(self.prediction(key)["payload"])
                self.trace(key, "SUBMIT", "ACCEPTED" if receipt else error, payload["model_version"],
                           {"http_status": status, "receipt_id": receipt["receipt_id"] if receipt else None})

    def settle(self):
        rows = self.rows("""
            SELECT p.event,p.payload,s.bar AS start,t.bar AS target FROM predictions p
            LEFT JOIN bars s ON s.scope=p.scope AND s.day=json_extract(p.payload,'$.as_of')
            LEFT JOIN bars t ON t.scope=p.scope AND t.day=json_extract(p.payload,'$.target_date')
            WHERE p.scope=? AND p.receipt IS NOT NULL AND json_extract(p.payload,'$.status')='PREDICTED'
        """)
        with self.db:
            for row in rows:
                if row["start"] is None or row["target"] is None:
                    self.db.execute("DELETE FROM outcomes WHERE scope=? AND event=?", (self.scope, row["event"]))
                    continue
                payload = json.loads(row["payload"])
                truth = int(json.loads(row["target"])["close"] > json.loads(row["start"])["close"])
                probability = payload["probability_up"]
                self.db.execute("""
                    INSERT INTO outcomes VALUES(?,?,?,?,?,?) ON CONFLICT(scope,event) DO UPDATE SET
                    actual_up=excluded.actual_up,brier=excluded.brier
                    WHERE actual_up<>excluded.actual_up
                """, (self.scope, row["event"], payload["target_date"], truth, probability,
                      (probability - truth) ** 2))

    def latest_attempt(self):
        row = self.one("""
            SELECT p.payload FROM attempts a JOIN predictions p ON p.scope=a.scope AND p.event=a.key
            WHERE a.scope=? AND a.kind='prediction' ORDER BY a.id DESC LIMIT 1
        """)
        return json.loads(row["payload"]) if row else None

    def export(self):
        if self.exported == self.db.total_changes:
            return
        traces = [json.loads(row[0]) for row in self.db.execute("SELECT payload FROM traces ORDER BY id")]
        for row in traces:
            del row["schema_version"], row["evidence_id"]
        predictions, evidence = [], []
        attempts = self.db.execute("""
            SELECT a.*,COALESCE(p.payload,t.payload) AS payload FROM attempts a
            LEFT JOIN predictions p ON a.kind='prediction' AND p.scope=a.scope AND p.event=a.key
            LEFT JOIN traces t ON a.kind='evidence' AND t.scope=a.scope AND t.wire_key=a.key
            WHERE a.done=1 ORDER BY a.id
        """)
        counts = {}
        for row in attempts:
            payload = json.loads(row["payload"])
            record = {"payload": payload, "http_status": row["status"], "timestamp_utc": row["timestamp"],
                      "receipt": json.loads(row["receipt"]) if row["receipt"] else None, "error": row["error"]}
            if row["kind"] == "prediction":
                key = (row["scope"], row["key"])
                counts[key] = counts.get(key, 0) + 1
                record.update({name: payload[name] for name in ("roll_no", "session_id", "event_id")})
                record["attempt_no"] = counts[key]
                predictions.append(record)
            else:
                evidence.append(record)
        outcomes = [dict(row) for row in self.db.execute(
            "SELECT scope,event AS event_id,target_date,actual_up,probability_up,brier FROM outcomes ORDER BY scope,target_date"
        )]
        for name, records in (
            ("predictions", predictions), ("agent_events", traces),
            ("agent_receipts", evidence), ("outcomes", outcomes),
        ):
            path = self.path / f"{name}.jsonl"
            temporary = path.with_suffix(".tmp")
            temporary.write_text("".join(wire_json(record) + "\n" for record in records), encoding="utf-8", newline="\n")
            temporary.replace(path)
        self.exported = self.db.total_changes

    def close(self):
        try:
            self.export()
        finally:
            self.db.close()
