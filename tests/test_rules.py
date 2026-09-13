from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

from tests.conftest import ANCHOR, events_for

from anomaly_detection.rules import (
    ALL_RULES,
    RULE_BURST,
    RULE_MASS_DELETE,
    RULE_NEW_IP,
    RULE_OFF_HOURS,
    apply_rules,
    burst_activity,
    mass_deletion,
    new_ip_after_baseline,
    off_hours_activity,
    summarise,
)


def test_burst_fires_only_above_the_threshold(enrich, rules_config):
    config = replace(rules_config, max_events_per_hour=10)
    quiet = burst_activity(enrich(events_for("u001", 10, ANCHOR, timedelta(minutes=1))), config)
    assert quiet.empty

    noisy = burst_activity(enrich(events_for("u001", 20, ANCHOR, timedelta(seconds=30))), config)
    assert noisy["user_id"].tolist() == ["u001"]
    assert noisy.loc[0, "rule"] == RULE_BURST
    assert noisy.loc[0, "value"] == 20


def test_burst_counts_per_clock_hour_not_per_sliding_window(enrich, rules_config):
    config = replace(rules_config, max_events_per_hour=10)
    # 16 events spread over two clock hours: 8 in each, so no rule should fire.
    rows = events_for("u001", 16, ANCHOR.replace(minute=30), timedelta(minutes=8))
    assert burst_activity(enrich(rows), config).empty


def test_off_hours_needs_both_a_high_ratio_and_enough_events(enrich, rules_config):
    config = replace(rules_config, off_hours_ratio=0.3, min_events_for_ratio=10)
    night = ANCHOR.replace(hour=2)

    too_few = off_hours_activity(enrich(events_for("u001", 5, night, timedelta(minutes=5))), config)
    assert too_few.empty

    rows = events_for("u001", 12, night, timedelta(minutes=5)) + events_for(
        "u001", 8, ANCHOR.replace(hour=12), timedelta(minutes=5)
    )
    hit = off_hours_activity(enrich(rows), config)
    assert hit["user_id"].tolist() == ["u001"]
    assert hit.loc[0, "rule"] == RULE_OFF_HOURS
    assert hit.loc[0, "value"] == 0.6


def test_new_ip_ignores_addresses_seen_during_the_baseline(enrich, rules_config):
    config = replace(rules_config, baseline_days=2, min_new_ip_events=3)
    rows = (
        events_for("u001", 5, ANCHOR, timedelta(minutes=10), ip="10.0.0.1")
        + events_for("u001", 5, ANCHOR + timedelta(hours=1), timedelta(minutes=10), ip="10.0.0.2")
        + events_for("u001", 5, ANCHOR + timedelta(days=3), timedelta(minutes=10), ip="10.0.0.2")
    )
    assert new_ip_after_baseline(enrich(rows), config).empty


def test_new_ip_fires_for_an_address_appearing_after_the_baseline(enrich, rules_config):
    config = replace(rules_config, baseline_days=2, min_new_ip_events=3)
    rows = events_for("u001", 5, ANCHOR, timedelta(minutes=10), ip="10.0.0.1") + events_for(
        "u001", 4, ANCHOR + timedelta(days=3), timedelta(minutes=10), ip="203.0.113.7"
    )
    hit = new_ip_after_baseline(enrich(rows), config)
    assert hit["user_id"].tolist() == ["u001"]
    assert hit.loc[0, "rule"] == RULE_NEW_IP
    assert hit.loc[0, "value"] == 4


def test_new_ip_respects_the_minimum_event_count(enrich, rules_config):
    config = replace(rules_config, baseline_days=2, min_new_ip_events=5)
    rows = events_for("u001", 5, ANCHOR, timedelta(minutes=10), ip="10.0.0.1") + events_for(
        "u001", 2, ANCHOR + timedelta(days=3), timedelta(minutes=10), ip="203.0.113.7"
    )
    assert new_ip_after_baseline(enrich(rows), config).empty


def test_mass_deletion_counts_deletes_per_day(enrich, rules_config):
    config = replace(rules_config, max_deletes_per_day=5)
    rows = events_for("u001", 6, ANCHOR, timedelta(minutes=10), action_type="delete")
    hit = mass_deletion(enrich(rows), config)
    assert hit.loc[0, "rule"] == RULE_MASS_DELETE
    assert hit.loc[0, "value"] == 6

    spread = events_for(
        "u001", 3, ANCHOR, timedelta(minutes=10), action_type="delete"
    ) + events_for(
        "u001", 3, ANCHOR + timedelta(days=1), timedelta(minutes=10), action_type="delete"
    )
    assert mass_deletion(enrich(spread), config).empty


def test_apply_rules_and_summarise_aggregate_per_user(enrich, rules_config):
    config = replace(rules_config, max_events_per_hour=10, max_deletes_per_day=5)
    rows = events_for("u001", 20, ANCHOR, timedelta(seconds=30), action_type="delete")

    findings = apply_rules(enrich(rows), config)
    assert set(findings["rule"]) == {RULE_BURST, RULE_MASS_DELETE}

    summary = summarise(findings).set_index("user_id")
    assert summary.loc["u001", "rules_fired"] == 2
    assert summary.loc["u001", "rules"] == f"{RULE_BURST}, {RULE_MASS_DELETE}"


def test_summarise_of_nothing_is_an_empty_frame_with_the_right_columns(enrich, rules_config):
    quiet = apply_rules(enrich(events_for("u001", 3, ANCHOR.replace(hour=12))), rules_config)
    assert quiet.empty
    assert list(summarise(quiet).columns) == ["user_id", "rules_fired", "rules"]
    assert len(ALL_RULES) == 4
