"""Persistent alert episodes and a single supervised retraining worker."""

import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

from src.data import read_bars
from src.drift import CONFIRMATIONS, distribution_reference, matured_signals
from src.features import feature_frame
from src.lifecycle_train import evaluation_split, snapshot
from src.replay_contract import valid_date, wire_json
from src.train import load_model, write_json


def model_from(path, dataset):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not valid_date(manifest["trained_through"]) or not manifest["model_version"]:
        raise ValueError("Invalid model manifest")
    model = load_model(path)
    reference = manifest.get("drift_reference")
    if reference is None:
        try:
            bars, _ = read_bars(dataset)
            fitting = [bar for bar in bars if bar["date"] <= manifest["trained_through"]]
            reference = distribution_reference(feature_frame(fitting)) if fitting else {}
        except (ValueError, OSError):
            reference = {}
    return manifest, model, reference, path


class Lifecycle:
    def __init__(self, agent):
        self.agent = agent
        self.store = agent.store
        scope = hashlib.sha256(self.store.scope.encode()).hexdigest()[:16]
        self.workspace = (self.store.path / "lifecycle" / scope).resolve()
        with self.store.db:
            self.store.db.execute("""
                CREATE TABLE IF NOT EXISTS retrain_jobs(
                    scope TEXT NOT NULL, id TEXT NOT NULL, event TEXT NOT NULL, trigger TEXT NOT NULL,
                    signal TEXT NOT NULL, as_of TEXT NOT NULL, trigger_sha TEXT, state TEXT NOT NULL,
                    checked_day TEXT, attempt_path TEXT, result TEXT,
                    PRIMARY KEY(scope,id), UNIQUE(scope,trigger,signal)
                )
            """)
            self.store.db.execute(
                "UPDATE retrain_jobs SET state='PENDING',checked_day=NULL WHERE scope=? AND state='RUNNING'",
                (self.store.scope,),
            )

    async def restore(self):
        initial = str(self.agent.settings.manifest.resolve())
        active = self.store.get("active_model")
        choices = list(dict.fromkeys(path for path in (active, self.store.get("fallback_model"), initial) if path))
        for path in choices:
            try:
                serving = await asyncio.to_thread(model_from, path, self.agent.settings.dataset)
            except Exception as exc:
                with self.store.db:
                    self.store.trace(None, "ERROR", "MODEL_UNAVAILABLE", None, {
                        "error_type": type(exc).__name__, "model_manifest": Path(path).name,
                    })
            else:
                if active and path != active:
                    with self.store.db:
                        self.store.put("active_model", path)
                        self.store.trace(None, "ERROR", "FALLBACK_RESTORED", serving[0]["model_version"], {})
                return serving
        return None

    def performance(self, model_version):
        outcomes = self.store.rows("""
            SELECT o.target_date,o.actual_up,o.probability_up,b.baseline_up FROM outcomes o
            JOIN forecasts_baseline b ON b.scope=o.scope AND b.event=o.event
            JOIN predictions p ON p.scope=o.scope AND p.event=o.event
            WHERE o.scope=? AND json_extract(p.payload,'$.model_version')=?
            ORDER BY o.target_date DESC LIMIT 30
        """, model_version)
        return matured_signals(outcomes[::-1])

    def observe(self, event, day, digest, trigger, version, signals, performance):
        actionable = []
        for signal, detected in signals.items():
            if detected is None:
                continue
            witness = event if signal == "feature" else performance["last_target"]
            identity = f"episode:{signal}:{version}"
            episode = self.store.get(identity, {"count": 0, "active": False, "witness": None})
            if episode["witness"] == witness:
                continue
            count = episode["count"] + 1 if detected else 0
            new = count >= CONFIRMATIONS and not episode["active"]
            self.store.put(identity, {"count": count, "active": bool(detected and (episode["active"] or new)),
                                      "witness": witness})
            if new:
                actionable.append(signal)
        if actionable:
            key = uuid4().hex
            self.store.db.execute("""
                INSERT INTO retrain_jobs(scope,id,event,trigger,signal,as_of,trigger_sha,state)
                VALUES(?,?,?,?,?,?,?,'PENDING')
            """, (self.store.scope, key, event, trigger, ",".join(actionable), day, digest))
            self.store.trace(event, "RETRAIN_REQUESTED", "QUEUED", version, {
                "job_id": key, "trigger_evidence_id": trigger, "signals": actionable,
                "data_sha256": digest, "label_cutoff": day, "confirmations": CONFIRMATIONS,
            }, send=True)

    def pending(self):
        return self.store.rows("""
            SELECT * FROM retrain_jobs WHERE scope=? AND state IN ('PENDING','WAITING')
            ORDER BY rowid
        """)

    def record(self, job, state, action, outcome, details, *, day=None, result=None, version=None):
        self.store.db.execute("""
            UPDATE retrain_jobs SET state=?,checked_day=COALESCE(?,checked_day),result=COALESCE(?,result)
            WHERE scope=? AND id=?
        """, (state, day, wire_json(result) if result is not None else None, self.store.scope, job["id"]))
        self.store.trace(job["event"], action, outcome, version or self.agent.version, {
            "job_id": job["id"], "trigger_evidence_id": job["trigger"], **details,
        }, send=True)

    async def execute(self, directory):
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "src.lifecycle_train", str(directory / "job.json"),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
            env={**os.environ, "MLFLOW_ENABLE_TELEMETRY": "false",
                 "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
        try:
            _, diagnostic = await asyncio.wait_for(process.communicate(), timeout=180)
        except (TimeoutError, asyncio.CancelledError):
            if process.returncode is None:
                process.kill()
            await process.wait()
            raise
        if process.returncode != 0:
            # Local diagnostics are retained outside central evidence.
            (directory / "worker-error.log").write_bytes(diagnostic)
            raise RuntimeError("Retraining process failed")

    async def process(self, job, day):
        incumbent = self.agent.serving
        history = self.store.history(day)
        split, description = None, {"latest_visible_date": day, "reason": "NO_VALID_HISTORY_OR_INCUMBENT"}
        if incumbent and history:
            split, description = await asyncio.to_thread(evaluation_split, history, incumbent[0])
        if split is None:
            with self.store.db:
                if job["state"] != "WAITING":
                    self.record(job, "WAITING", "TRAIN", "BLOCKED_INSUFFICIENT_LABELS", description, day=day)
                else:
                    self.store.db.execute("UPDATE retrain_jobs SET checked_day=? WHERE scope=? AND id=?",
                                          (day, self.store.scope, job["id"]))
            return
        train, gate = split
        directory = self.workspace / job["id"] / uuid4().hex
        running = False
        try:
            directory.mkdir(parents=True)
            await asyncio.to_thread(snapshot, directory / "snapshot.csv", history)
            write_json(directory / "job.json", {
                "job_id": job["id"], "trigger_evidence_id": job["trigger"], "workspace": str(self.workspace),
                "incumbent_manifest": str(incumbent[3]),
            })
            with self.store.db:
                self.store.db.execute(
                    "UPDATE retrain_jobs SET attempt_path=? WHERE scope=? AND id=?",
                    (str(directory), self.store.scope, job["id"]),
                )
                self.record(job, "RUNNING", "TRAIN", "STARTED", {
                    **description, "label_cutoff": train["label_date"].max(),
                    "evaluation_label_cutoff": gate["label_date"].max(),
                    "dataset_sha256": hashlib.sha256((directory / "snapshot.csv").read_bytes()).hexdigest(),
                }, day=day)
            running = True
            await self.execute(directory)
            result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
            candidate = result["manifest"]
            verified = await asyncio.to_thread(model_from, directory / "model_manifest.json", self.agent.settings.dataset)
            if candidate != verified[0]:
                raise RuntimeError("Candidate manifest differs from the run export")
        except asyncio.CancelledError:
            if running:
                with self.store.db:
                    self.record(job, "PENDING", "TRAIN", "INTERRUPTED", {"label_cutoff": day})
            raise
        except Exception as exc:
            failure = directory / "failure.json"
            failed_run = json.loads(failure.read_text(encoding="utf-8")) if failure.is_file() else {}
            with self.store.db:
                self.record(job, "FAILED", "TRAIN", "FAILED", {"error_type": type(exc).__name__,
                            "label_cutoff": train["label_date"].max(), **failed_run})
                self.record(job, "FAILED", "REJECT", "TRAINING_FAILED", {"retained_model_version": self.agent.version})
            return

        gate_result = candidate["quality_gate"]
        lineage = {key: candidate[key] for key in (
            "dataset_sha256", "dvc_revision_md5", "dvc_pointer", "trained_through", "evaluated_through", "mlflow_run_id"
        )}
        old = incumbent[0]
        deployment = {
            **lineage, "old_model_version": old["model_version"], "old_model_sha256": old["model_sha256"],
            "new_model_version": candidate["model_version"], "new_model_sha256": candidate["model_sha256"],
        }
        with self.store.db:
            self.record(job, "RUNNING", "TRAIN", "SUCCEEDED", {**lineage, "label_cutoff": candidate["trained_through"]})
            self.record(job, "RUNNING", "QUALITY_CHECK", "PASS" if gate_result["passed"] else "FAIL", {
                **lineage, **gate_result, "metrics": candidate["validation_metrics"],
            })
            if gate_result["passed"]:
                self.store.put("fallback_model", str(incumbent[3]))
                self.store.put("active_model", str(verified[3]))
                self.record(job, "PROMOTED", "PROMOTE", "PROMOTED", {
                    **deployment, "serving_model_version": candidate["model_version"],
                    "activation": "committed_sqlite_pointer", "model_manifest": str(verified[3].relative_to(self.workspace)),
                }, result=result, version=candidate["model_version"])
            else:
                self.record(job, "REJECTED", "REJECT", "REJECTED", {
                    **deployment, "serving_model_version": old["model_version"],
                }, result=result)
        if gate_result["passed"]:
            # No scheduling point between durable commit and publishing the in-memory model.
            self.agent.serving = verified

    async def loop(self):
        while True:
            day = self.store.get("latest_visible_date")
            if day:
                for job in self.pending():
                    if job["state"] == "PENDING" or job["checked_day"] != day:
                        await self.process(job, day)
            await asyncio.sleep(0.2)
