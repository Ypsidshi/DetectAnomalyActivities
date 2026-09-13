from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from anomaly_detection.config import ModelConfig
from anomaly_detection.features import FEATURE_COLUMNS
from anomaly_detection.model import score_users

rng = np.random.default_rng(7)


def _feature_frame(n_normal: int = 40) -> pd.DataFrame:
    rows = [
        {
            "user_id": f"u{i:03d}",
            "total_events": 500 + rng.integers(-40, 40),
            "active_days": 20,
            "events_per_active_day": 25.0,
            "max_events_per_hour": 6,
            "mean_hour": 13.0,
            "std_hour": 2.4,
            "night_ratio": 0.03,
            "weekend_ratio": 0.02,
            "unique_ips": 1,
            "unique_files": 300,
            "download_ratio": 0.08,
            "delete_ratio": 0.04,
        }
        for i in range(n_normal)
    ]
    outlier = dict(rows[0])
    outlier.update(
        user_id="outlier",
        total_events=9000,
        max_events_per_hour=280,
        night_ratio=0.85,
        unique_ips=37,
        download_ratio=0.7,
    )
    return pd.DataFrame([*rows, outlier])


def test_scores_are_normalised_and_ranked():
    scored = score_users(_feature_frame(), ModelConfig())

    assert scored["anomaly_score"].between(0, 1).all()
    assert scored["anomaly_score"].is_monotonic_decreasing
    assert scored.loc[0, "user_id"] == "outlier"
    assert bool(scored.loc[0, "ml_flag"])


def test_scaling_keeps_a_small_ratio_feature_relevant():
    """Without StandardScaler the large-magnitude columns dominate the splits."""
    features = _feature_frame()
    # The only abnormal thing about this user is a ratio in [0, 1].
    features.loc[len(features) - 1, ["total_events", "max_events_per_hour", "unique_ips"]] = [
        500,
        6,
        1,
    ]
    features.loc[len(features) - 1, "night_ratio"] = 0.95

    scored = score_users(features, ModelConfig()).set_index("user_id")
    assert scored.loc["outlier", "anomaly_score"] > scored["anomaly_score"].median()


def test_nan_features_are_rejected_loudly():
    features = _feature_frame(5)
    features.loc[0, FEATURE_COLUMNS[0]] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        score_users(features, ModelConfig())
