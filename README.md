# NVDA Market Intelligence

NVDA next-session direction research service under development. See [PLAN.md](PLAN.md), [DECISIONS.md](DECISIONS.md) and [RUBRIC.md](RUBRIC.md).

## Instructor contacts

- hammad.majeed@nu.edu.pk
- abdullahbin.zahid@isb.nu.edu.pk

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
