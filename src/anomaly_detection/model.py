"""Unsupervised scoring with IsolationForest.

The prototype used the raw ``predict`` output (-1 / 1). Two changes make it
usable: features are standardised first (IsolationForest splits on raw values,
so ``total_events`` in the thousands otherwise dominates ``night_ratio`` in
[0, 1]), and users are ranked by a continuous score instead of a binary flag.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ModelConfig
from .features import FEATURE_COLUMNS

logger = logging.getLogger(__name__)


def build_pipeline(config: ModelConfig) -> Pipeline:
    """Scaler + IsolationForest as a single fit/predict unit."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "forest",
                IsolationForest(
                    contamination=config.contamination,
                    n_estimators=config.n_estimators,
                    random_state=config.random_state,
                ),
            ),
        ]
    )


def score_users(features: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    """Return ``user_id | anomaly_score | ml_flag`` sorted by score, descending.

    ``anomaly_score`` is in [0, 1] after min-max normalisation: 1 is the most
    anomalous user in the batch. ``ml_flag`` is the model's own decision.
    """
    matrix = features[FEATURE_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("Feature matrix contains NaN or inf values")

    pipeline = build_pipeline(config)
    pipeline.fit(matrix)

    # score_samples: the lower, the more abnormal -> negate for a natural order.
    raw = -pipeline.score_samples(matrix)
    spread = raw.max() - raw.min()
    normalised = (raw - raw.min()) / spread if spread > 0 else np.zeros_like(raw)

    result = pd.DataFrame(
        {
            "user_id": features["user_id"].to_numpy(),
            "anomaly_score": normalised.round(4),
            "ml_flag": pipeline.predict(matrix) == -1,
        }
    )

    logger.info(
        "IsolationForest flagged %d of %d users (contamination=%.2f)",
        int(result["ml_flag"].sum()),
        len(result),
        config.contamination,
    )
    return result.sort_values("anomaly_score", ascending=False).reset_index(drop=True)
