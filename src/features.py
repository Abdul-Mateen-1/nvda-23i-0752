"""Build causal features and align each label to its observation date."""

import numpy as np
import pandas as pd

from src.data import validate_bars

FEATURES = ("return_1", "momentum_5", "volatility_10", "price_range", "relative_volume_10")


def feature_frame(bars):
    validate_bars(bars)
    frame = pd.DataFrame(bars)
    close = frame["close"]
    returns = close.pct_change()
    previous_volume = frame["volume"].shift(1).rolling(10).mean()
    next_close = close.shift(-1)
    features = pd.DataFrame({
        "date": frame["date"],
        "return_1": returns,
        "momentum_5": close.pct_change(5),
        "volatility_10": returns.rolling(10).std(ddof=0),
        "price_range": (frame["high"] - frame["low"]) / close,
        # A one-share floor keeps an all-zero history defined.
        "relative_volume_10": np.log1p(frame["volume"] / previous_volume.clip(lower=1)),
        "label_date": frame["date"].shift(-1),
        "target": next_close.gt(close).where(next_close.notna()).astype("Int8"),
        "baseline_up": close.gt(close.shift(1)).where(close.shift(1).notna())
        .rolling(60, min_periods=1).mean().clip(0.05, 0.95),
    })
    return features.replace([np.inf, -np.inf], np.nan)
