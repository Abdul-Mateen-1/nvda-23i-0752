"""Isolated DVC, MLflow and supervised retraining process."""

import argparse
import csv
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import joblib
import yaml

from src.data import COLUMNS, read_bars, sha256
from src.drift import distribution_reference
from src.features import FEATURES, feature_frame
from src.train import MODEL_SPECS, before, fit, load_model, predict_up, scores, write_json

GATE_ROWS = 30
FIT_MIN = 120
FIT_WINDOW = 160
MIN_BRIER_GAIN = 0.005
MAX_BALANCED_ACCURACY_DROP = 0.05


def evaluation_split(bars, incumbent):
    frame = feature_frame(bars).dropna(subset=[*FEATURES, "target", "baseline_up"])
    cutoff = max(incumbent["trained_through"], incumbent.get("evaluated_through", incumbent["trained_through"]))
    unseen = frame.loc[frame["date"] > cutoff]
    gate = unseen.tail(GATE_ROWS)
    train = before(frame, gate).tail(FIT_WINDOW) if len(gate) == GATE_ROWS else frame.iloc[:0]
    details = {"available_labels": len(frame), "unseen_labels": len(unseen), "gate_minimum": GATE_ROWS,
               "fit_minimum": FIT_MIN, "incumbent_cutoff": cutoff, "latest_visible_date": bars[-1]["date"]}
    if len(gate) < GATE_ROWS or len(train) < FIT_MIN:
        return None, details
    if gate["target"].nunique() != 2 or train["target"].nunique() != 2:
        return None, {**details, "reason": "BOTH_CLASSES_REQUIRED"}
    return (train, gate), details


def gate_check(candidate, incumbent, baseline):
    criteria = {
        "minimum_brier_gain": MIN_BRIER_GAIN, "maximum_balanced_accuracy_drop": MAX_BALANCED_ACCURACY_DROP,
        "maximum_baseline_brier_excess": 0.0,
    }
    passed = (
        incumbent["brier"] - candidate["brier"] >= MIN_BRIER_GAIN
        and candidate["brier"] <= baseline["brier"]
        and candidate["balanced_accuracy"] >= incumbent["balanced_accuracy"] - MAX_BALANCED_ACCURACY_DROP
    )
    return passed, criteria


def snapshot(path, bars):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(bars)


def run_dvc(workspace, dataset):
    def command(*args):
        subprocess.run([sys.executable, "-m", "dvc", *args], cwd=workspace, check=True,
                       timeout=60, capture_output=True, env={**os.environ, "DVC_NO_ANALYTICS": "true"})

    if not (workspace / ".dvc").exists():
        command("init", "--no-scm")
    # No Git mutations in replay. The content-addressed workspace cache is retained with evidence.
    command("add", str(dataset.relative_to(workspace)))
    pointer = dataset.with_suffix(".csv.dvc")
    md5 = yaml.safe_load(pointer.read_text(encoding="utf-8"))["outs"][0]["md5"]
    if hashlib.md5(dataset.read_bytes(), usedforsecurity=False).hexdigest() != md5:
        raise RuntimeError("DVC content mismatch")
    return pointer, md5


def train_job(job_path):
    from mlflow import MlflowClient

    config = json.loads(job_path.read_text(encoding="utf-8"))
    workspace = Path(config["workspace"])
    output = job_path.parent
    dataset = output / "snapshot.csv"
    pointer, revision = run_dvc(workspace, dataset)
    bars, _ = read_bars(dataset)
    incumbent_path = Path(config["incumbent_manifest"])
    incumbent_manifest = json.loads(incumbent_path.read_text(encoding="utf-8"))
    incumbent_model = load_model(incumbent_path)
    split, description = evaluation_split(bars, incumbent_manifest)
    if split is None:
        raise ValueError(f"Insufficient safe labels: {description}")
    train, gate = split
    tracking_root = workspace / "mlflow"
    tracking_root.mkdir(exist_ok=True)
    client = MlflowClient(tracking_uri="sqlite:///" + (tracking_root / "runs.sqlite").as_posix())
    experiment_name = "nvda-replay-lifecycle"
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(
        experiment_name, artifact_location=(tracking_root / "artifacts").as_uri()
    )
    run = client.create_run(experiment_id, tags={"mlflow.runName": "retrain-" + config["job_id"]})
    run_id = run.info.run_id
    try:
        cutoff = train["label_date"].max()
        evaluated = gate["label_date"].max()
        dataset_digest = sha256(dataset)
        params = {
            "trigger_evidence_id": config["trigger_evidence_id"], "job_id": config["job_id"],
            "dataset_sha256": dataset_digest, "dvc_revision_md5": revision, "trained_through": cutoff,
            "evaluated_through": evaluated, "incumbent_version": incumbent_manifest["model_version"],
            "fit_rows": len(train), "gate_rows": len(gate), "model_family": "logistic",
            "logistic_C": MODEL_SPECS["logistic"].get_params()["logisticregression__C"],
        }
        for key, value in params.items():
            client.log_param(run_id, key, value)
        candidate = fit(MODEL_SPECS["logistic"], train)
        metrics = {
            "candidate": scores(gate["target"], predict_up(candidate, gate)),
            "incumbent": scores(gate["target"], predict_up(incumbent_model, gate)),
            "baseline": scores(gate["target"], gate["baseline_up"]),
        }
        passed, criteria = gate_check(metrics["candidate"], metrics["incumbent"], metrics["baseline"])
        for model, values in metrics.items():
            for name, value in values.items():
                client.log_metric(run_id, f"{model}_{name}", value)
        client.set_tag(run_id, "quality_gate", "PASS" if passed else "FAIL")
        artifact = output / "model.joblib"
        joblib.dump(candidate, artifact, compress=3)
        model_sha = sha256(artifact)
        manifest_path = output / "model_manifest.json"
        manifest = {
            "model_path": artifact.name, "model_version": "nvda-" + model_sha[:16], "model_sha256": model_sha,
            "features": list(FEATURES), "model_family": "logistic", "trained_through": cutoff,
            "evaluated_through": evaluated, "training_rows": len(train), "dataset_sha256": dataset_digest,
            "dataset_path": dataset.relative_to(workspace).as_posix(),
            "dvc_pointer": pointer.relative_to(workspace).as_posix(), "dvc_revision_md5": revision,
            "mlflow_run_id": run_id, "trigger_evidence_id": config["trigger_evidence_id"],
            "incumbent_version": incumbent_manifest["model_version"], "validation_metrics": metrics,
            "quality_gate": {"passed": passed, "criteria": criteria, "first_prediction_date": gate["date"].iloc[0],
                             "last_label_date": evaluated, "rows": len(gate)},
            "drift_reference": distribution_reference(train),
        }
        write_json(manifest_path, manifest)
        for path in (artifact, manifest_path, pointer):
            client.log_artifact(run_id, str(path))
        downloaded = Path(client.download_artifacts(run_id, artifact.name))
        if sha256(downloaded) != model_sha:
            raise RuntimeError("MLflow artifact hash mismatch")
        reloaded = load_model(manifest_path)
        if not (predict_up(reloaded, gate) == predict_up(candidate, gate)).all():
            raise RuntimeError("Reloaded candidate predictions changed")
        client.set_terminated(run_id, status="FINISHED")
        tracked = client.get_run(run_id)
        write_json(output / "result.json", {
            "manifest": manifest, "run": {"id": run_id, "status": tracked.info.status,
                                          "params": tracked.data.params, "metrics": tracked.data.metrics},
        })
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        write_json(output / "failure.json", {"mlflow_run_id": run_id, "status": "FAILED"})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    job = parser.parse_args().job
    workspace = Path(json.loads(job.read_text(encoding="utf-8"))["workspace"])
    # A surviving child from a hard parent crash cannot fit concurrently with a resumed job.
    with closing(sqlite3.connect(workspace / "worker-lock.sqlite", timeout=170)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        train_job(job)
