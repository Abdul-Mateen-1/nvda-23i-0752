"""Student inspection API and replay lifecycle entry point."""

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, CONTENT_TYPE_LATEST, generate_latest

from src.replay_agent import ReplayAgent
from src.replay_contract import Settings
from src.replay_store import Store


def metrics_for(store):
    registry = CollectorRegistry()
    accepted = Counter("nvda_predictions_total", "Accepted prediction records", ["status"], registry=registry)
    for label in ("PREDICTED", "ABSTAINED"):
        count = store.one("""
            SELECT count(*) FROM predictions WHERE scope=? AND receipt IS NOT NULL
            AND json_extract(payload,'$.status')=?
        """, label)[0]
        accepted.labels(label).inc(count)
    failures = Counter("nvda_data_validation_failures_total", "Failed data validation checks", registry=registry)
    failures.inc(store.one("""
        SELECT count(*) FROM traces WHERE scope=? AND json_extract(payload,'$.action')='VALIDATE'
        AND json_extract(payload,'$.outcome')='FAILED'
    """)[0])
    Gauge("nvda_drift_detected", "Latest observed drift flag", registry=registry).set(
        int(store.get("drift_detected", False))
    )
    retrains = Counter("nvda_model_retrains_total", "Completed retraining outcomes", ["outcome"], registry=registry)
    for outcome, action, result in (("promoted", "PROMOTE", "PROMOTED"),
                                    ("rejected", "REJECT", "REJECTED"), ("failed", "TRAIN", "FAILED")):
        retrains.labels(outcome).inc(store.one("""
            SELECT count(*) FROM traces WHERE scope=? AND json_extract(payload,'$.action')=?
            AND json_extract(payload,'$.outcome')=?
        """, action, result)[0])
    histogram = Histogram("nvda_prediction_latency_seconds", "Event processing time excluding polling", registry=registry)
    for row in store.rows("SELECT seconds FROM latencies WHERE scope=?"):
        histogram.observe(row["seconds"])
    submissions = Counter("nvda_submission_failures_total", "Unsuccessful prediction POST attempts", registry=registry)
    submissions.inc(store.one("""
        SELECT count(*) FROM attempts WHERE scope=? AND kind='prediction' AND done=1 AND receipt IS NULL
    """)[0])
    matured = store.one("SELECT count(*),avg(brier) FROM outcomes WHERE scope=?")
    Gauge("nvda_matured_predictions", "Accepted predictions with valid released outcomes", registry=registry).set(matured[0])
    Gauge("nvda_matured_brier_score", "Mean loss on matured predictions", registry=registry).set(
        matured[1] if matured[1] is not None else float("nan")
    )
    feature_psi = Gauge("nvda_feature_psi", "Latest PSI by monitored feature", ["feature"], registry=registry)
    for feature, value in store.get("feature_monitor", {}).get("statistics", {}).items():
        feature_psi.labels(feature).set(value)
    performance = store.get("matured_monitor", {})
    for name, description in (("brier_excess", "Matured Brier minus forecast-time baseline Brier"),
                              ("mean_signed_error", "Matured mean predicted probability minus actual outcome")):
        Gauge("nvda_matured_" + name, description, registry=registry).set(performance.get(name, float("nan")))
    queue = Gauge("nvda_retrain_jobs", "Persistent retraining requests by current state", ["state"], registry=registry)
    for state in ("PENDING", "WAITING", "RUNNING", "PROMOTED", "REJECTED", "FAILED"):
        queue.labels(state).set(store.one("SELECT count(*) FROM retrain_jobs WHERE scope=? AND state=?", state)[0])
    return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)


def create_app(settings=None, *, drift_observer=None):
    @asynccontextmanager
    async def lifespan(app):
        config = settings if settings is not None else Settings.from_env()
        store = Store(config)
        agent = ReplayAgent(config, store, drift_observer=drift_observer)
        app.state.agent = agent
        tasks = []
        try:
            await agent.prepare()
            tasks.append(asyncio.create_task(agent.export_loop()))
            if config.mode == "replay":
                tasks.extend((asyncio.create_task(agent.poll_loop()), asyncio.create_task(agent.evidence_loop()),
                              asyncio.create_task(agent.lifecycle.loop())))
            yield
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            store.close()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health(request: Request):
        return {"status": "ok", "roll_no": request.app.state.agent.settings.roll}

    @app.get("/ready")
    async def ready(request: Request):
        agent = request.app.state.agent
        ready_now = bool(agent.serving and agent.offline_ready and not agent.auth_failed)
        return JSONResponse({"ready": ready_now, "model_version": agent.version},
                            status_code=200 if ready_now else 503)

    @app.get("/prediction/latest")
    async def latest(request: Request):
        payload = request.app.state.agent.store.latest_attempt()
        if payload is None:
            raise HTTPException(404, "No prediction attempted")
        return payload

    @app.get("/metrics")
    async def metrics(request: Request):
        return metrics_for(request.app.state.agent.store)

    @app.get("/agent/status")
    async def status(request: Request):
        agent = request.app.state.agent
        store = agent.store
        return {
            "roll_no": agent.settings.roll, "last_event_id": store.get("last_event_id"),
            "state": store.get("phase"), "last_action": store.get("last_action"),
            "model_version": agent.version, "drift_detected": store.get("drift_detected"),
            "last_receipt_id": store.get("last_receipt_id"),
        }

    return app


app = create_app()
