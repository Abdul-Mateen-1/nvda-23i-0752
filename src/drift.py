"""Fixed-reference monitoring on validated features and matured predictions."""

import numpy as np

FEATURE_COLUMNS = ("return_1", "volatility_10", "relative_volume_10")
FEATURE_WINDOW = 20
REFERENCE_MIN = 120
PSI_THRESHOLD = 1.5
PSI_UNSAFE = 1.5
OUTCOME_WINDOW = 30
BRIER_EXCESS = 0.05
RESIDUAL_LIMIT = 0.15
CONFIRMATIONS = 2


def distribution_reference(frame):
    features = frame[list(FEATURE_COLUMNS)].dropna()
    if len(features) < REFERENCE_MIN:
        return {}
    reference = {}
    for name in FEATURE_COLUMNS:
        values = features[name].to_numpy()
        cuts = np.unique(np.quantile(values, [0.2, 0.4, 0.6, 0.8]))
        counts = np.bincount(np.searchsorted(cuts, values, side="right"), minlength=len(cuts) + 1)
        reference[name] = {
            "cuts": cuts.tolist(), "counts": counts.tolist(), "rows": len(values),
        }
    return reference


def feature_drift(frame, reference):
    recent = frame[list(FEATURE_COLUMNS)].dropna().tail(FEATURE_WINDOW)
    details = {"window": len(recent), "minimum": FEATURE_WINDOW, "reference_minimum": REFERENCE_MIN,
               "threshold": PSI_THRESHOLD, "unsafe_threshold": PSI_UNSAFE}
    if len(recent) < FEATURE_WINDOW or not reference:
        return None, False, details
    scores, reference_rows = {}, {}
    for name in FEATURE_COLUMNS:
        bins = reference[name]
        expected = np.asarray(bins["counts"], dtype=float) + 0.5
        actual = np.bincount(np.searchsorted(bins["cuts"], recent[name], side="right"),
                             minlength=len(expected)).astype(float) + 0.5
        expected /= expected.sum()
        actual /= actual.sum()
        scores[name] = float(np.sum((actual - expected) * np.log(actual / expected)))
        reference_rows[name] = bins["rows"]
    details.update(statistics=scores, reference_rows=reference_rows)
    return max(scores.values()) >= PSI_THRESHOLD, sum(v >= PSI_UNSAFE for v in scores.values()) >= 2, details


def matured_signals(outcomes):
    recent = outcomes[-OUTCOME_WINDOW:]
    details = {"window": len(recent), "minimum": OUTCOME_WINDOW,
               "brier_excess_threshold": BRIER_EXCESS, "absolute_residual_threshold": RESIDUAL_LIMIT}
    if len(recent) < OUTCOME_WINDOW:
        return None, None, details
    actual = np.asarray([row["actual_up"] for row in recent])
    prediction = np.asarray([row["probability_up"] for row in recent])
    baseline = np.asarray([row["baseline_up"] for row in recent])
    loss = float(np.mean((prediction - actual) ** 2))
    baseline_loss = float(np.mean((baseline - actual) ** 2))
    residual = float(np.mean(prediction - actual))
    details.update(brier=loss, baseline_brier=baseline_loss,
                   brier_excess=loss - baseline_loss, mean_signed_error=residual,
                   first_target=recent[0]["target_date"], last_target=recent[-1]["target_date"])
    return loss - baseline_loss >= BRIER_EXCESS, abs(residual) >= RESIDUAL_LIMIT, details
