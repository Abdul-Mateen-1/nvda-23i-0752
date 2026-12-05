# Retraining and serving evidence

All data and Brier scores in the promotion and rejection runs come from the repository's DVC-tracked NVDA history. These are selected local development windows, not private replay results.

| Scenario | Candidate Brier | Incumbent Brier | Causal baseline Brier | Observed state |
|---|---:|---:|---:|---|
| Actual historical feature shift at the loopback mock | 0.235153 | 0.248130 | 0.250343 | Blocked at first, resumed automatically and promoted |
| Synthetic alert on unmodified historical bars | 0.256976 | 0.267375 | 0.253444 | Rejected because the candidate lost to the baseline |
| Injected unavailable incumbent-manifest path | N/A | N/A | N/A | Training subprocess failed and the incumbent remained active |

The promotion candidate used training labels through 2016-12-13 and was evaluated on a common 30-label block ending 2017-01-30. The accepted prediction named `during-train` used the incumbent. `after-promotion` used the new hash and version. A new service instance restored the active model from SQLite. A separate DVC workspace recovered the candidate snapshot using only the pointer and content-addressed cache. Its SHA-256 matched the manifest.

- [Promotion run, gate and MLflow export](promotion/artifact/result.json) and [mock-observed predictions and job](promotion/observed.json).
- [Rejection run, gate and MLflow export](synthetic-trigger-rejection/artifact/result.json).
- [Injected failure trace](synthetic-failure/agent_events.jsonl).
- [Development calibration](calibration.json). The thresholds were chosen from this development history and are not claims of statistical significance or private replay robustness.

The scenario directories contain actual local JSONL traces, central-format evidence receipts and accepted mock payloads. The artifact directories include normalized DVC snapshot bytes and pointers, and model artifacts where a fit succeeded.
