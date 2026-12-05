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
