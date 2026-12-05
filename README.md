# NVDA Market Intelligence

**[Open Instructor Replay Setup](https://nvda-23i-0752.onrender.com/)** · [Check service readiness](https://nvda-23i-0752.onrender.com/ready)

Once the service owner configures replay access, the instructor enters the
market API base URL in the form and selects **Start replay**. The agent then
polls the instructor's API, makes predictions as sessions open, and submits
them automatically. The form accepts the URL alone. While the Render service
is in offline mode, **Start replay** is disabled.

## What the project does

NVDA Market Intelligence is an MLOps open-lab project that estimates the
direction of NVDA's closing price in the next trading session. It combines
reproducible model training, a FastAPI service, and a replay agent that can
adapt to changes in the incoming market data.

| Stage | What happens |
| --- | --- |
| Data and training | DVC tracks the initial and changed NVDA snapshots. Training compares candidate models on chronological splits and records metrics and artifacts in MLflow. |
| Replay and prediction | The agent validates incoming market bars, builds features using data available at the time, and submits eligible predictions. SQLite stores pending submissions, receipts, and outcomes. |
| Drift and model updates | The agent monitors changes in market features and outcomes. Confirmed drift can trigger retraining, and a candidate replaces the serving model only if it passes the quality gate. |
| Monitoring and delivery | Prometheus scrapes service metrics, Grafana shows replay activity, and Alertmanager can send Slack alerts. GitHub Actions builds and tests the container and publishes a commit-tagged image. |

Use the [local Compose stack](#local-docker-compose-stack) to run the service
without instructor credentials. For an end-to-end test, see
[local replay](#student-rest-api-and-local-replay). The project plan,
design decisions, and grading evidence are documented in
[PLAN.md](PLAN.md), [DECISIONS.md](DECISIONS.md), and [RUBRIC.md](RUBRIC.md).

## Contributors

- Hammad Majeed, course instructor · [hammad.majeed@nu.edu.pk](mailto:hammad.majeed@nu.edu.pk)
- Abdullah Bin Zahid, course instructor · [abdullahbin.zahid@isb.nu.edu.pk](mailto:abdullahbin.zahid@isb.nu.edu.pk)

## Render preview

[Deploy the free Docker web service on Render](https://render.com/deploy?repo=https://github.com/Abdul-Mateen-1/nvda-23i-0752).
The blueprint starts the API in offline mode. Use the Compose deployment
with persistent storage for unattended replay and monitoring.
Render Free can sleep without inbound traffic and clears local state on
restart. The public preview is useful for checking the replay form and API.

## Local Docker Compose stack

Run these commands from the repository root with Docker running.

```console
docker compose up --build -d
docker compose ps
docker compose exec api python -m pytest -q
```

Compose defaults to offline mode and needs no `.env` to start. The image
recovers both CSVs from the packaged DVC cache at build time and serves with
one API worker. The changed snapshot is available as `/data/nvda.csv`.

- [API readiness](http://127.0.0.1:8000/ready)
- [Prometheus scrape target](http://127.0.0.1:9090/targets)
- [Grafana](http://127.0.0.1:3001) with a provisioned Prometheus data source
- [Alertmanager](http://127.0.0.1:9093)

The `evidence` volume mounted at `/evidence` preserves SQLite state, replay
snapshots, receipts, and model artifacts across container replacement.
`docker compose down` stops the stack and keeps the volumes. Alertmanager
starts with a local receiver as a placeholder for Slack.

### Enable Slack alerts locally

Copy `.env.example` to `.env` if needed, then set `SLACK_WEBHOOK_URL` in
that private file. The Slack Compose override passes it only to Alertmanager.

```console
docker compose -f compose.yaml -f compose.slack.yaml up -d --no-build prometheus alertmanager
docker compose exec alertmanager amtool --alertmanager.url=http://localhost:9093 alert add NVDAWebhookTest --annotation "summary=NVDA Alertmanager webhook test"
```

Check the channel selected when installing the webhook. This test checks the
Alertmanager-to-Slack delivery. The `NVDADataValidationFailure` rule fires
when Prometheus observes a new validation failure during replay. Use both
Compose files when restarting the stack with Slack enabled.

### Instructor URL setup

Keep `MARKET_API_URL` blank and set `DATA_MODE=replay` in the private
`.env`. Set `ROLL_NO`, `SESSION_ID`, and `MARKET_API_TOKEN` before
starting. Set `REPLAY_SETUP_ORIGIN` to the approved instructor origin
(for example `https://market.example.edu`, including a port if required).
Anyone with the public link can submit a URL at the approved origin until
replay is configured. Keep the market token in the service environment.

On the VM, point a public DNS name at the server, allow inbound TCP 80 and
443, and set `PUBLIC_APP_HOST` to that name. Start the stack with the HTTPS
proxy. Add `-f compose.slack.yaml` only when a valid webhook is configured.

```console
docker compose -f compose.yaml -f compose.public.yaml -f compose.slack.yaml up --build -d
```

When the instructor opens `https://<PUBLIC_APP_HOST>/`, the setup window
asks for the API base URL. Submit the URL without `/v1`.
The agent starts polling automatically and remembers the URL in `/evidence`
across restarts. The window accepts one configuration per evidence volume.
The proxy exposes only the setup page and its form endpoint. Use SSH
tunneling for FastAPI inspection and access to the monitoring services.
For direct environment setup, supply `MARKET_API_URL` at startup.

### Training in Compose

```console
docker compose exec -T api python -m src.lab_train
```

This trains from the configured development CSV in offline mode. In replay
mode it uses the newest contiguous valid history already recorded for the
configured session. It writes the experiment under `/evidence/manual-training`.
Automatic drift-triggered training and promotion are handled by the replay
agent. Use manual training for development or verification outside grading.

GitHub Actions runs the container test suite on pushes and pull requests.
A successful push to `main` publishes `ghcr.io/abdul-mateen-1/nvda-23i-0752:sha-<commit>`.

## Offline training foundation

Use Python 3.13. From the repository root in a clean virtual environment:

```console
python -m pip install -r requirements.txt
python -m dvc pull
python -m pytest -q
python -m src.train
```

The default training command uses the changed snapshot and writes a model and manifest under `evidence/runtime/model`. To reproduce the initial snapshot experiment, run:

```console
python -m src.train --dataset data/initial.csv --output evidence/runtime/initial
```

The SQLite MLflow store is `mlflow.db`, with local artifacts in `mlruns/`. Inspect your runs with `mlflow ui --backend-store-uri sqlite:///mlflow.db`. Paths can be set with DATASET_PATH, EVIDENCE_PATH and MLFLOW_TRACKING_URI, or the training flags. The command verifies the dataset against its DVC pointer before training.

The packaged DVC remote contains only the two normalized NVDA snapshots. The original multi-ticker file is excluded from Git. If you have the original supplied CSV, audit and regenerate the snapshots in a separate directory with `python -m src.data all_stocks_5yr.csv --output data/rebuilt`. Compare the resulting SHA-256 values with [data_manifest.json](evidence/data_manifest.json).

Use the checked-in [changed model manifest](evidence/training/changed/model_manifest.json) and [initial model manifest](evidence/training/initial/model_manifest.json) for recorded runs. Each directory includes the corresponding MLflow export and model bytes. The final prediction is an estimate from the last historical observation, whose next-session outcome is unavailable. Historical performance does not guarantee future skill or returns.

## Student REST API and local replay

Run the student service with one worker from the repository root:

```console
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Offline is the default. Use a DVC-recovered CSV with DATASET_PATH and a verified artifact manifest with MODEL_MANIFEST_PATH. The default model is the changed training artifact. Offline only checks local dependencies and leaves /prediction/latest at 404 until a prediction has been attempted. Replay requires ROLL_NO, SESSION_ID, MARKET_API_URL and MARKET_API_TOKEN. Use HTTPS on a shared network. Plain HTTP is accepted for loopback development only. BARS_LIMIT defaults to 750 and POLL_SECONDS is a fallback for the server cadence. EVIDENCE_PATH defaults to evidence/runtime. The announced evidence cutoff can be configured using EVIDENCE_DEADLINE_UTC when the server omits it. The instructor session field takes precedence.

The five inspection routes are /health, /ready, /prediction/latest, /metrics and /agent/status. Agent states are OFFLINE, WAITING, OPEN, CLOSED, FINISHED and AUTH_ERROR, with null before the first verified replay session. Last action is the latest recorded contract action. SQLite under EVIDENCE_PATH contains raw snapshots, corrected bars, pending submissions, receipts and settled outcomes. Keep that directory when restarting. A single worker owns each replay identity.

For a self-contained local verification, recover the snapshots with `python -m dvc pull` and run `python -m pytest -q tests/test_replay.py`. The integration test starts its own loopback mock and configures the fault sequence. Set MOCK_EVIDENCE_OUTPUT to export the observed local receipts and payloads. The recorded example is in [evidence/mock-replay](evidence/mock-replay/README.md).

To launch the simulator separately, set DATASET_PATH to data/changed.csv and set ROLL_NO, SESSION_ID and MARKET_API_TOKEN to matching disposable test values in both terminals. Start the mock:

```console
python -m uvicorn src.mock_market:standalone --factory --host 127.0.0.1 --port 8001
```

Then set DATA_MODE to replay, MARKET_API_URL to http://127.0.0.1:8001 and MODEL_MANIFEST_PATH to evidence/training/initial/model_manifest.json in the student terminal. Start the student service with the same command above. The mock releases historical slices every 25 seconds and introduces a malformed bar that it repairs on the next release. The historical cutoff of the initial artifact precedes all simulated event dates.

## Drift and autonomous retraining

Replay monitors fixed-reference PSI on returns, volatility and relative volume. Matured forecasts are monitored against their forecast-time causal baseline. Thresholds and window choices are documented in DECISIONS.md. The agent queues confirmed episodes in SQLite and trains in a separate CPU-bounded process. Delayed jobs resume as soon as a later snapshot provides sufficient leakage-safe labels. The active manifest and fallback survive process restart.

Retraining writes immutable snapshots, DVC pointers, model artifacts and run exports beneath `EVIDENCE_PATH/lifecycle/<scope>`. The same directory holds the DVC cache and the MLflow tracking database at `mlflow/runs.sqlite`. To restore a snapshot, use `python -m dvc checkout <job>/<attempt>/snapshot.csv.dvc` from that scope directory with its cache intact. To inspect the real runs locally, start `mlflow ui --backend-store-uri sqlite:///mlflow/runs.sqlite` from the scope directory. Prediction serving does not depend on the MLflow UI.

The metrics endpoint exposes PSI by feature, matured Brier excess and signed error, and persistent job counts by state alongside the required counters. To reproduce the lifecycle scenarios after `python -m dvc pull`:

```console
python -m pytest -q tests/test_replay.py -k "real_drift or rejection or matured or fixed_reference"
```

Recorded results are in [evidence/lifecycle](evidence/lifecycle/README.md).
