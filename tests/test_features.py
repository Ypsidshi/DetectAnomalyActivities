from __future__ import annotations

from datetime import timedelta

import pytest
from tests.conftest import ANCHOR, events_for, make_events

from anomaly_detection.features import FEATURE_COLUMNS, build_user_features, enrich_events


def test_enrich_rejects_empty_input(rules_config):
    with pytest.raises(ValueError, match="No events"):
        enrich_events(make_events([]), rules_config)


def test_time_flags_follow_the_configured_working_window(enrich):
    enriched = enrich(
        [
            {"timestamp": ANCHOR.replace(hour=12)},  # Monday noon
            {"timestamp": ANCHOR.replace(hour=3)},  # Monday night
            {"timestamp": ANCHOR + timedelta(days=5, hours=2)},  # Saturday noon
        ]
    )
    assert enriched["is_night"].tolist() == [False, True, False]
    assert enriched["is_weekend"].tolist() == [False, False, True]
    assert enriched["is_off_hours"].tolist() == [False, True, True]


def test_single_event_user_gets_zero_std_instead_of_nan(enrich):
    features = build_user_features(enrich([{"user_id": "u001", "timestamp": ANCHOR}]))
    assert features.loc[0, "std_hour"] == 0.0
    assert features[FEATURE_COLUMNS].notna().all().all()


def test_feature_aggregates_match_the_raw_events(enrich):
    rows = events_for("u001", 4, ANCHOR) + events_for("u002", 2, ANCHOR, ip="10.0.0.9")
    features = build_user_features(enrich(rows)).set_index("user_id")

    assert features.loc["u001", "total_events"] == 4
    assert features.loc["u001", "max_events_per_hour"] == 4
    assert features.loc["u001", "active_days"] == 1
    assert features.loc["u001", "events_per_active_day"] == 4
    assert features.loc["u002", "unique_ips"] == 1
    assert list(features.columns) == FEATURE_COLUMNS
