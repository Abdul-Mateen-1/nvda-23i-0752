"""Compare causal NVDA classifiers, track runs and export a selected model."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import read_bars, sha256
from src.features import FEATURES, feature_frame

SEED = 42
MODEL_SPECS = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, random_state=SEED)),
    "random_forest": RandomForestClassifier(
        n_estimators=80, max_depth=4, min_samples_leaf=20, random_state=SEED, n_jobs=1
    ),
}


def before(frame, evaluation):
    """Exclude labels whose next close falls inside the evaluation block."""
    return frame.loc[frame["label_date"] < evaluation["date"].iloc[0]]


def fit(model, rows):
    if rows["target"].nunique() != 2:
        raise ValueError("Training requires both classes")
    return clone(model).fit(rows[list(FEATURES)], rows["target"].astype(int))


def scores(target, probabilities):
    target = np.asarray(target, dtype=int)
    directions = np.asarray(probabilities) > 0.5
    return {
        "accuracy": accuracy_score(target, directions),
        "balanced_accuracy": (
            balanced_accuracy_score(target, directions) if np.unique(target).size == 2 else None
        ),
        "f1": f1_score(target, directions, zero_division=0),
        "brier": brier_score_loss(target, probabilities),
    }


def predict_up(model, rows):
    return model.predict_proba(rows[list(FEATURES)])[:, list(model.classes_).index(1)]


def compare(frame):
    labeled = frame.dropna(subset=[*FEATURES, "target"]).reset_index(drop=True)
    if len(labeled) < 100 or frame.iloc[-1][list(FEATURES)].isna().any():
        raise ValueError("Need at least 100 usable labeled rows and a usable final observation")
    holdout = labeled.iloc[len(labeled) * 4 // 5:]
    development = before(labeled, holdout)
    predictions = []
    boundaries = []
    for train_indices, test_indices in TimeSeriesSplit(n_splits=4).split(development):
        validation = development.iloc[test_indices].copy()
        train = before(development.iloc[train_indices], validation)
        for name, model in MODEL_SPECS.items():
            validation[name] = predict_up(fit(model, train), validation)
        predictions.append(validation)
        boundaries.append({
            "train_rows": len(train), "train_label_cutoff": train["label_date"].max(),
            "validation_start": validation["date"].iloc[0],
            "validation_end": validation["date"].iloc[-1],
            "validation_rows": len(validation),
        })
    oof = pd.concat(predictions)
    names = ["baseline_up", *MODEL_SPECS]
    validation_scores = {name: scores(oof["target"], oof[name]) for name in names}
    selected = min(MODEL_SPECS, key=lambda name: validation_scores[name]["brier"])
    tested = holdout.copy()
    for name, model in MODEL_SPECS.items():
        tested[name] = predict_up(fit(model, development), holdout)
    return selected, labeled, {
        "walk_forward": validation_scores,
        "holdout": {name: scores(tested["target"], tested[name]) for name in names},
        "walk_forward_folds": boundaries,
        "walk_forward_rows": len(oof),
        "holdout_rows": len(holdout),
        "holdout_start": holdout["date"].iloc[0],
        "holdout_end": holdout["date"].iloc[-1],
        "holdout_fit_label_cutoff": development["label_date"].max(),
    }


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_model(manifest_path):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact = manifest_path.parent / manifest["model_path"]
    if sha256(artifact) != manifest["model_sha256"]:
        raise ValueError("Model SHA-256 mismatch")
    return joblib.load(artifact)


def train(dataset, output, tracking_uri):
    import mlflow
    from mlflow import MlflowClient

    data_bytes = dataset.read_bytes()
    data_sha = hashlib.sha256(data_bytes).hexdigest()
    pointer = dataset.with_suffix(dataset.suffix + ".dvc")
    dvc_revision = yaml.safe_load(pointer.read_text(encoding="utf-8"))["outs"][0]["md5"]
    if hashlib.md5(data_bytes, usedforsecurity=False).hexdigest() != dvc_revision:
        raise ValueError("Training snapshot does not match its DVC pointer")
    bars, info = read_bars(dataset)
    if info["source_sha256"] != data_sha:
        raise ValueError("Training snapshot changed while reading it")
    frame = feature_frame(bars)
    selected, labeled, evaluation = compare(frame)
    latest = frame.iloc[[-1]]
    output.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("nvda-historical-foundation")
    client = MlflowClient()
    exported_runs = []
    for name, estimator in MODEL_SPECS.items():
        model = fit(estimator, labeled)
        probability = float(predict_up(model, latest)[0])
        with TemporaryDirectory(dir=output) as scratch:
            artifact = Path(scratch) / "model.joblib"
            joblib.dump(model, artifact, compress=3)
            digest = sha256(artifact)
            artifact_name = f"nvda-{digest[:16]}.joblib"
            artifact = artifact.rename(Path(scratch) / artifact_name)
            with mlflow.start_run(run_name=f"{dataset.stem}-{name}") as run:
                mlflow.log_params({
                    "model_family": name, "snapshot": dataset.name,
                    "dataset_sha256": data_sha, "dvc_revision_md5": dvc_revision,
                    "trained_through": labeled["label_date"].max(),
                    "training_rows": len(labeled), "random_seed": SEED,
                    "features": ",".join(FEATURES), "sklearn_version": sklearn.__version__,
                })
                mlflow.log_params({
                    key: value for key, value in estimator.get_params().items()
                    if isinstance(value, (int, float, str, bool))
                })
                for split in ("walk_forward", "holdout"):
                    for method in (name, "baseline_up"):
                        prefix = "model" if method == name else "baseline"
                        mlflow.log_metrics({
                            f"{split}_{prefix}_{key}": value
                            for key, value in evaluation[split][method].items() if value is not None
                        })
                mlflow.set_tags({
                    "selected_for_snapshot": str(name == selected).lower(), "model_sha256": digest
                })
                manifest = {
                    "model_path": artifact_name,
                    "model_version": artifact_name.removesuffix(".joblib"),
                    "model_sha256": digest, "model_family": name,
                    "trained_through": labeled["label_date"].max(),
                    "training_rows": len(labeled), "dataset_path": dataset.as_posix(),
                    "dataset_sha256": data_sha, "dvc_pointer": pointer.as_posix(),
                    "dvc_revision_md5": dvc_revision, "mlflow_run_id": run.info.run_id,
                    "features": list(FEATURES), "sklearn_version": sklearn.__version__,
                    "selection_rule": "Lowest pooled expanding-window Brier among supervised candidates",
                    "validation_metrics": evaluation, "inference_as_of": latest["date"].iloc[0],
                    "probability_up": probability, "direction": "UP" if probability > 0.5 else "DOWN",
                }
                write_json(Path(scratch) / "model_manifest.json", manifest)
                mlflow.log_artifacts(scratch)
                run_id = run.info.run_id
            tracked = client.get_run(run_id)
            # Preserve portable evidence without machine paths or MLflow's local user tag.
            exported_runs.append({
                "run_id": run_id, "status": tracked.info.status,
                "start_time_ms": tracked.info.start_time, "end_time_ms": tracked.info.end_time,
                "params": tracked.data.params, "metrics": tracked.data.metrics,
                "artifact_files": [item.path for item in client.list_artifacts(run_id)],
                "manifest": manifest,
            })
            downloaded = client.download_artifacts(run_id, artifact_name)
            if sha256(downloaded) != digest:
                raise RuntimeError("Tracked model SHA-256 mismatch")
            artifact.replace(output / artifact_name)
            if name == selected:
                (Path(scratch) / "model_manifest.json").replace(output / "model_manifest.json")
    write_json(output / "mlflow_runs.json", exported_runs)
    final = output / "model_manifest.json"
    restored = float(predict_up(load_model(final), latest)[0])
    manifest = json.loads(final.read_text(encoding="utf-8"))
    if not np.isclose(restored, manifest["probability_up"], rtol=0, atol=1e-12):
        raise RuntimeError("Reloaded model probability changed")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(os.getenv("DATASET_PATH", "data/changed.csv")))
    parser.add_argument("--output", type=Path, default=Path(os.getenv("EVIDENCE_PATH", "evidence/runtime/model")))
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    args = parser.parse_args()
    print(json.dumps(train(args.dataset, args.output, args.tracking_uri), indent=2))
