"""Feature engineering: raw events -> one row per user.

The rule engine and the model both consume the output of this module, so the
definition of "night", "burst" and so on exists in exactly one place.
"""

from __future__ import annotations

import logging

import pandas as pd

from .config import RulesConfig

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "total_events",
    "active_days",
    "events_per_active_day",
    "max_events_per_hour",
    "mean_hour",
    "std_hour",
    "night_ratio",
    "weekend_ratio",
    "unique_ips",
    "unique_files",
    "download_ratio",
    "delete_ratio",
]


def enrich_events(events: pd.DataFrame, rules: RulesConfig) -> pd.DataFrame:
    """Add the time-derived columns every downstream step relies on."""
    if events.empty:
        raise ValueError("No events to analyse: generate or load a dataset first.")

    df = events.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["date"] = df["timestamp"].dt.floor("D")
    df["hour_bucket"] = df["timestamp"].dt.floor("h")
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"] >= 5
    df["is_night"] = (df["hour"] < rules.work_start_hour) | (df["hour"] >= rules.work_end_hour)
    df["is_off_hours"] = df["is_night"] | df["is_weekend"]
    return df


def build_user_features(enriched: pd.DataFrame) -> pd.DataFrame:
    """Aggregate enriched events into the per-user feature matrix."""
    grouped = enriched.groupby("user_id")

    features = pd.DataFrame(
        {
            "total_events": grouped.size(),
            "active_days": grouped["date"].nunique(),
            "mean_hour": grouped["hour"].mean(),
            # std is undefined for a single event; 0 means "no spread observed".
            "std_hour": grouped["hour"].std().fillna(0.0),
            "night_ratio": grouped["is_night"].mean(),
            "weekend_ratio": grouped["is_weekend"].mean(),
            "unique_ips": grouped["ip"].nunique(),
            "unique_files": grouped["file_id"].nunique(),
            "download_ratio": grouped["action_type"].apply(lambda s: (s == "download").mean()),
            "delete_ratio": grouped["action_type"].apply(lambda s: (s == "delete").mean()),
        }
    )

    per_hour = enriched.groupby(["user_id", "hour_bucket"]).size()
    features["max_events_per_hour"] = per_hour.groupby("user_id").max()
    features["events_per_active_day"] = features["total_events"] / features["active_days"]

    features = features[FEATURE_COLUMNS].reset_index()
    logger.info("Built %d feature rows x %d features", len(features), len(FEATURE_COLUMNS))
    return features
