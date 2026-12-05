"""Run a reproducible training experiment without changing the serving model."""

import json
import os
from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import mkdtemp

from src.lifecycle_train import run_dvc, snapshot
from src.replay_contract import Settings
from src.replay_store import Store
from src.train import train


def main():
    paths = Settings.from_env(mode="offline")
    root = paths.evidence / "manual-training"
    root.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(dir=root)).resolve()
    dataset = paths.dataset.resolve()
    if os.getenv("DATA_MODE") == "replay":
        saved = paths.evidence / "replay-url"
        url = paths.url or (saved.read_text(encoding="utf-8").strip() if saved.exists() else "")
        config = Settings.from_env(market_url=url)
        with closing(Store(config)) as store:
            bars = store.history(date.max.isoformat())
        if not bars:
            raise SystemExit("No valid replay data has been recorded for this session.")
        dataset = run / "snapshot.csv"
        snapshot(dataset, bars)
        run_dvc(run, dataset)
    manifest = train(dataset, run / "model", f"sqlite:///{(run / 'mlflow.db').as_posix()}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
