# Rubric to evidence

The checks below describe the required evidence. Stage 1 establishes the plan, decisions, mapping, Git history and AI log.

| Criterion | Evidence and marks |
|---|---|
| Planning and engineering process (10) | Initial plan commit (3), justified decisions and risks (3), incremental commits with debugging notes (2), individualized exercise and supporting evidence in challenge.md (2). |
| Data pipeline and versioning (10) | Source manifest and reproducible NVDA normalization (3), tested date/OHLC/volume/malformed validation and repairs (4), two actual DVC snapshot hashes and clean-checkout retrieval (3). |
| ML design and evaluation (15) | Chronological boundaries and causal feature/label assertions (5), model rationale and held-out Brier, accuracy, balanced accuracy and coverage versus a causal baseline (4), authoritative replay receipts and scorer for clean timely coverage (4) and probability skill (2). |
| Experiment and model lifecycle (10) | Genuine MLflow runs with parameters, metrics, data lineage and artifacts (4), checksum-verified versioned model reload (3), promotion/rejection and rollback gate evidence (3). |
| DevOps and deployment (15) | Fresh Compose boot, networking and restart persistence (6), push Actions test/build run (5), available versioned registry image and digest (2), config, credentials and redaction checks (2). |
| Agent and orchestration (15) | Startup and mock phase progression with real tool/action traces (6), authenticated deadline-bounded submission and duplicate/timeout/restart receipts (5), lifecycle evidence outbox receipts and FINISHED drain with delayed label settlement (4). |
| Monitoring and adaptation (15) | Prometheus scrape and Grafana queries for accepted status-labeled predictions, validation failures, drift, retrain outcomes, event latency and submission failures (4), redacted Alertmanager-to-Slack delivery (3), measured drift and automatic trigger/deferred resume (4), retraining/gate/actual deployment and fallback (4). |
| Testing (5) | Meaningful executable cases for data quality, dates/label leakage, prediction wire contract, duplicates and promotion/fallback (4), passing fresh-build suite (1). |
| AI prompt quality and verification (5) | Specific decomposition (1), constraints/context (1), iterative debugging with actual follow-ups (1), observed verification (1), parent links, decisions and reflection (1). |
| Kubernetes bonus (up to 5) | Working deployment with probes (3) and demonstrated scaling (2). Instructor grade cap applies. |

Replay skill uses 2 × clamp(1 − model mean Brier / baseline mean Brier, 0, 1). If baseline loss is zero, full skill marks require zero model loss. Clean-event coverage is proportional and official eligibility is decided by the instructor. Mandatory Prometheus names are nvda_predictions_total, nvda_data_validation_failures_total, nvda_drift_detected, nvda_model_retrains_total, nvda_prediction_latency_seconds and nvda_submission_failures_total.

## Submission checks

- Submit repository URL and final SHA through the designated channel at minute 240. Confirm institutional roll formatting and instructor read access.
- Required logical files are README.md, PLAN.md, DECISIONS.md, compose.yaml, .env.example, Dockerfile, .github/workflows/, .dvc/ plus a DVC pointer or pipeline, src/, tests/, challenge.md, monitoring/, evidence/, prompts.jsonl and submission.json.
- submission.json requires roll_no, repo_url, plan_path, compose_path, test_command, train_command, evidence_path, prompt_log_path, model_manifest_path, ci_workflow_path and challenge_path. The model manifest carries path/version/hash, training cutoff, dataset hash/DVC revision, MLflow run ID and metrics. Submit final SHA outside the manifest.
- Verify docker compose up --build -d, documented single test and train commands inside deployment, configuration-only mode switch, readiness and restart. Make evidence readable by the evaluator or export it redacted. Retain replay raw snapshots and traces in persistent storage. Central prediction acceptance is an independent automated submission.
