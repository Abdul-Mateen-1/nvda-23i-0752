import json

import numpy as np
import pandas as pd
import pytest

from src.data import read_bars, validate_bars
from src.features import FEATURES, feature_frame
from src.train import MODEL_SPECS, before, compare, fit, load_model


def bars(count=160):
    dates = pd.bdate_range("2020-01-01", periods=count).strftime("%Y-%m-%d")
    return [
        {"date": day, "open": 10, "low": 9, "high": 14, "close": 10 + i % 4, "volume": 0}
        for i, day in enumerate(dates)
    ]


@pytest.mark.parametrize(("column", "value", "error"), [
    ("date", "2020-1-01", "date"),
    ("date", "2020-02-30", "date"),
    ("date", "20200101", "YYYY-MM-DD"),
    ("open", float("nan"), "finite positive"),
    ("high", float("inf"), "finite positive"),
    ("low", 0, "finite positive"),
    ("close", -1, "finite positive"),
    ("open", "10", "finite positive"),
    ("close", True, "finite positive"),
    ("open", 8, "bounds"),
    ("open", 15, "bounds"),
    ("close", 8, "bounds"),
    ("close", 15, "bounds"),
    ("high", 8, "bounds"),
    ("low", 15, "bounds"),
    ("volume", -1, "integer"),
    ("volume", 1.5, "integer"),
    ("volume", float("nan"), "integer"),
    ("volume", True, "integer"),
])
def test_invalid_bar(column, value, error):
    rows = bars(2)
    rows[0][column] = value
    with pytest.raises(ValueError, match=error):
        validate_bars(rows)


def test_date_order_and_zero_volume():
    rows = bars(2)
    assert validate_bars(rows) == rows
    with pytest.raises(ValueError, match="ascending order"):
        validate_bars(rows[::-1])
    with pytest.raises(ValueError, match="duplicate date"):
        validate_bars([*rows, rows[0]])


def test_csv_selects_only_nvda_and_rejects_fractional_volume(tmp_path):
    path = tmp_path / "bars.csv"
    header = "date,open,high,low,close,volume,Name\n"
    path.write_text(header + "2020-01-01,,,,,,OTHER\n2020-01-01,10,12,9,11,0,NVDA\n")
    rows, report = read_bars(path)
    assert rows[0]["volume"] == 0
    assert report["excluded_rows"] == 1
    path.write_text(header + "2020-01-01,10,12,9,11,0.00000000000000000000001,NVDA\n")
    with pytest.raises(ValueError, match="integer"):
        read_bars(path)


def test_matured_labels_ties_and_causal_features():
    rows = bars()
    rows[1]["close"] = rows[0]["close"]
    full = feature_frame(rows)
    shorter = feature_frame(rows[:50])
    assert full.iloc[0]["target"] == 0
    assert full.iloc[1]["target"] == 1
    assert full.iloc[0]["label_date"] == rows[1]["date"]
    assert full.iloc[1]["baseline_up"] == 0.05
    assert full.iloc[2]["baseline_up"] == 0.5
    pd.testing.assert_frame_equal(
        full.loc[:49, [*FEATURES, "baseline_up"]], shorter[[*FEATURES, "baseline_up"]]
    )
    assert pd.isna(shorter.iloc[-1]["target"])
    assert pd.isna(shorter.iloc[-1]["label_date"])
    assert np.isfinite(shorter.iloc[-1][list(FEATURES)].astype(float)).all()


def test_purges_labels_at_boundary_and_compares_models():
    frame = feature_frame(bars())
    purged = before(frame.iloc[:50], frame.iloc[50:])
    assert purged.iloc[-1]["label_date"] == frame.iloc[49]["date"]
    selected, labeled, report = compare(frame)
    assert selected in {"logistic", "random_forest"}
    assert labeled.iloc[-1]["label_date"] == frame.iloc[-1]["date"]
    assert report["holdout_fit_label_cutoff"] < report["holdout_start"]
    for fold in report["walk_forward_folds"]:
        assert fold["train_label_cutoff"] < fold["validation_start"]
    assert set(report["holdout"]) == {"baseline_up", "logistic", "random_forest"}
    assert all(set(metrics) == {"accuracy", "balanced_accuracy", "f1", "brier"}
               for metrics in report["holdout"].values())


def test_model_hash_is_checked_before_loading(tmp_path):
    (tmp_path / "model.joblib").write_bytes(b"tampered")
    manifest = tmp_path / "model_manifest.json"
    manifest.write_text(json.dumps({"model_path": "model.joblib", "model_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_model(manifest)

def test_logistic_scaler_only_observes_fit_rows():
    frame = feature_frame(bars()).dropna(subset=[*FEATURES, "target"])
    train = before(frame.iloc[:80], frame.iloc[80:])
    model = fit(MODEL_SPECS["logistic"], train)
    np.testing.assert_allclose(model.named_steps["standardscaler"].mean_, train[list(FEATURES)].mean())
    assert not hasattr(MODEL_SPECS["logistic"].named_steps["standardscaler"], "mean_")