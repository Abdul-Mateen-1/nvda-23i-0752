"""Student inspection API and replay lifecycle entry point."""

import asyncio
import hmac
import os
from contextlib import AsyncExitStack, asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, CONTENT_TYPE_LATEST, generate_latest

from src.replay_agent import ReplayAgent
from src.replay_contract import Settings
from src.replay_store import Store


class ReplaySetup(BaseModel):
    url: str = Field(max_length=2048)
    key: str = Field(max_length=256)


def replay_url(url, allowed_origin):
    parsed = urlsplit(url)
    if f"{parsed.scheme}://{parsed.netloc}" != allowed_origin or any(
        character.isspace() or character in "\\?#" for character in url
    ):
        raise ValueError("Unapproved instructor origin")
    return Settings.from_env(market_url=url)


SETUP_PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NVDA replay setup</title>
<dialog open>
  <h1>NVDA replay setup</h1>
  <form method="post" action="/setup">
    <p><label>Instructor API URL <input name="url" type="url" required maxlength="2048"></label></p>
    <p><label>Setup key <input name="key" type="password" required maxlength="256" autocomplete="off"></label></p>
    <button>Start replay</button>
    <p role="status"></p>
  </form>
</dialog>
<script>
const form = document.querySelector('form');
const status = document.querySelector('[role=status]');
form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const button = form.querySelector('button');
  button.disabled = true;
  try {
    const response = await fetch('/setup', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(Object.fromEntries(new FormData(form)))
    });
    if (response.ok) {
      form.reset();
      status.textContent = 'Replay started. The agent is polling for events.';
      return;
    }
    status.textContent = (await response.json()).detail || 'Setup was rejected.';
  } catch {
    status.textContent = 'Could not reach the application.';
  }
  button.disabled = false;
});
</script></html>"""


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
    async def running_agent(config):
        store = Store(config)
        agent = ReplayAgent(config, store, drift_observer=drift_observer)
        tasks = []
        try:
            await agent.prepare()
            tasks.append(asyncio.create_task(agent.export_loop()))
            if config.mode == "replay":
                tasks.extend((asyncio.create_task(agent.poll_loop()), asyncio.create_task(agent.evidence_loop()),
                              asyncio.create_task(agent.lifecycle.loop())))
            yield agent
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            store.close()

    @asynccontextmanager
    async def lifespan(app):
        setup_key = os.getenv("REPLAY_SETUP_KEY", "") if settings is None else ""
        setup_origin = os.getenv("REPLAY_SETUP_ORIGIN", "").rstrip("/")
        setup_mode = bool(setup_key and os.getenv("DATA_MODE") == "replay" and not os.getenv("MARKET_API_URL"))
        app.state.setup = None
        if setup_mode:
            if len(setup_key) < 24 or not setup_origin:
                raise ValueError("Web setup requires a setup key of at least 24 characters and REPLAY_SETUP_ORIGIN")
            offline = Settings.from_env(mode="offline")
            saved = offline.evidence / "replay-url"
            replay_url(setup_origin, setup_origin)
            config = replay_url(saved.read_text(encoding="utf-8").strip(), setup_origin) if saved.exists() else offline
            app.state.setup = (setup_key, setup_origin, saved, asyncio.Lock())
        else:
            config = settings if settings is not None else Settings.from_env()
        async with AsyncExitStack() as lifecycle:
            active = await lifecycle.enter_async_context(AsyncExitStack())
            app.state.lifecycle = lifecycle
            app.state.active = active
            app.state.agent = await active.enter_async_context(running_agent(config))
            yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def setup_page(request: Request):
        if request.app.state.agent.settings.mode == "replay":
            return HTMLResponse("Replay is configured.")
        page = SETUP_PAGE
        if request.app.state.setup is None:
            page = page.replace("<button>", "<button disabled>").replace(
                '<p role="status"></p>',
                '<p role="status">Waiting for the service owner to configure replay access.</p>',
            )
        return HTMLResponse(page, headers={"Cache-Control": "no-store"})

    @app.post("/setup", status_code=204)
    async def configure_replay(payload: ReplaySetup, request: Request):
        setup = request.app.state.setup
        if setup is None:
            raise HTTPException(404, "Web setup is disabled.")
        key, allowed_origin, saved, lock = setup
        if not hmac.compare_digest(payload.key.encode(), key.encode()):
            raise HTTPException(403, "Invalid setup key.")
        url = payload.url.strip()
        try:
            config = replay_url(url, allowed_origin)
        except ValueError:
            raise HTTPException(400, "Use the approved instructor API base URL and configure replay credentials first.") from None
        async with lock:
            if request.app.state.agent.settings.mode == "replay":
                raise HTTPException(409, "Replay is already configured.")
            active = request.app.state.active
            replacement = await request.app.state.lifecycle.enter_async_context(AsyncExitStack())
            try:
                agent = await replacement.enter_async_context(running_agent(config))
                temp = saved.with_suffix(".tmp")
                temp.write_text(config.url + "\n", encoding="utf-8")
                temp.replace(saved)
            except BaseException:
                await replacement.aclose()
                raise
            request.app.state.active = replacement
            request.app.state.agent = agent
            await active.aclose()
        return Response(status_code=204)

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
