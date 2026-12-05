# Stage 2 training evidence

## Local deployment verification

- A clean Docker build restored both DVC CSVs. Their SHA-256 values matched the data manifest.
- The final Linux container passed 36 tests. The web setup test rejects an incorrect key and an unapproved origin, then submits a real prediction to the local mock and recovers its receipt after restart.
- The Compose training command completed in offline mode and recorded MLflow artifacts under the evidence volume.
- The four local services started, and replacing the API container retained SQLite and the evidence volume. All six Grafana panel queries executed against Prometheus.
- Prometheus and Alertmanager validated their configurations. A placeholder secret verified the Slack mount. Caddy validated the HTTPS proxy configuration. External Slack delivery, certificate issuance, and instructor replay require the deployment environments.

The workspace input contains 619,040 rows and occupies 29,580,549 bytes. Its columns are date, open, high, low, close, volume and Name. It spans 2013-02-08 through 2018-02-07. The raw audit found 11 blank open values, 8 blank high values and 8 blank low values, all outside the NVDA subset. All 1,259 NVDA rows passed the chronological, duplicate, finite price, OHLC bounds and nonnegative integer volume checks. There were no zero-volume NVDA rows. Synthetic tests cover zero volume. See [data manifest](data_manifest.json) for exact hashes.

The initial snapshot has 944 rows through 2016-11-04. The changed snapshot has 1,259 rows through 2018-02-07. The changed snapshot adds 315 actual sessions. The latest session in each snapshot has no target.

All scores below are on the final chronological holdout of each snapshot. Walk-forward Brier is computed on pooled out-of-fold probabilities inside the earlier development period and drives selection among the supervised models.

| Snapshot | Method | Walk-forward Brier | Holdout accuracy | Holdout balanced accuracy | Holdout F1 | Holdout Brier |
|---|---|---:|---:|---:|---:|---:|
| Initial | Causal UP frequency | 0.2540 | 0.6043 | 0.5132 | 0.7500 | 0.2443 |
| Initial | Logistic Regression | 0.2549 | 0.5187 | 0.4805 | 0.6281 | 0.2494 |
| Initial | Random Forest | 0.2557 | 0.4973 | 0.4708 | 0.5913 | 0.2485 |
| Changed | Causal UP frequency | 0.2518 | 0.5360 | 0.4877 | 0.6778 | 0.2508 |
| Changed | Logistic Regression | 0.2512 | 0.5600 | 0.4965 | 0.7179 | 0.2442 |
| Changed | Random Forest | 0.2525 | 0.5320 | 0.4935 | 0.6569 | 0.2538 |

Logistic Regression won the supervised walk-forward comparison in both snapshots. The initial holdout favored the baseline, and the changed holdout favored Logistic Regression by 0.0066 Brier. Its changed-holdout balanced accuracy was close to 0.5. Historical results show limited and inconsistent skill across periods. The private replay remains a separate evaluation.

## Reproduction

DVC 3.67.1 pushed both snapshots into the packaged remote. A separate workspace containing only the DVC config, pointers and packaged remote started with no CSVs and no DVC cache. Running `python -m dvc pull` recovered both CSVs, and both SHA-256 values matched the data manifest.


MLflow 3.8.1 recorded four FINISHED runs. Each tracked artifact was downloaded and checked against its local model SHA-256. Run IDs, recorded parameters and metrics, fold boundaries, dataset revisions and artifact hashes are in the [initial exports](training/initial/mlflow_runs.json) and [changed exports](training/changed/mlflow_runs.json).

The initial Logistic Regression artifact reloaded with probability_up 0.5579676310903525 for 2016-11-04. The changed artifact reloaded with probability_up 0.5782133853038356 for 2018-02-07. Both used the final unlabeled observation and matched the stored probability.

Pytest passed 25 tests in 2.18 seconds. On this Windows host the global pytest temporary directory and prior cache had conflicting ownership. The clean rerun used a fresh workspace --basetemp under .venv and disabled the pytest cache provider.
