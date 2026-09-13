"""End-to-end check: generate a dataset, detect, evaluate against ground truth."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from anomaly_detection import db, report
from anomaly_detection.config import GeneratorConfig, Settings
from anomaly_detection.pipeline import detect, populate_database


@pytest.fixture(scope="module")
def settings(tmp_path_factory) -> Settings:
    tmp = tmp_path_factory.mktemp("pipeline")
    return Settings(
        db_path=tmp / "logs.db",
        report_dir=tmp / "reports",
        generator=GeneratorConfig(n_users=40, n_anomalous_users=8, period_days=30, seed=7),
    )


@pytest.fixture(scope="module")
def populated(settings) -> Settings:
    populate_database(settings)
    return settings


def test_generated_dataset_lands_in_sqlite(populated):
    with db.connect(populated.db_path) as conn:
        events = db.read_events(conn)
        labels = db.read_labels(conn)

    assert len(labels) == 40
    assert labels["is_anomalous"].sum() == 8
    assert len(events) > 1000
    assert events["timestamp"].is_monotonic_increasing
    assert set(events.columns) == {"user_id", "action_type", "file_id", "timestamp", "ip"}


def test_regenerating_replaces_instead_of_appending(populated):
    with db.connect(populated.db_path) as conn:
        before = db.count_events(conn)

    populate_database(populated)
    with db.connect(populated.db_path) as conn:
        assert db.count_events(conn) == before


def test_detection_finds_the_injected_anomalies(populated):
    result = detect(populated)
    metrics = result.metrics

    assert metrics is not None
    assert metrics["recall"] >= 0.8, f"missed too many: {metrics['missed_users']}"
    assert metrics["precision"] >= 0.5
    assert metrics["roc_auc"] >= 0.9
    # Every injected profile should be caught by at least one user.
    assert set(metrics["detected_by_profile"]) == {
        "exfiltration",
        "night_owl",
        "ip_hopper",
        "mass_deleter",
    }


def test_ranking_puts_true_anomalies_on_top(populated):
    result = detect(populated)
    with db.connect(populated.db_path) as conn:
        labels = db.read_labels(conn)

    top = result.top(6).merge(labels, on="user_id")
    assert top["is_anomalous"].sum() >= 4


def test_reports_are_written_and_valid_json(populated, tmp_path):
    result = detect(populated)

    console = report.render_console(result)
    assert "Top" in console and "precision" in console

    json_path = report.write_json(result, tmp_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["stats"]["users"] == 40
    assert payload["metrics"]["recall"] >= 0.8
    assert payload["flagged_users"], "expected at least one flagged user in the report"

    csv_path = report.write_csv(result, tmp_path)
    assert csv_path.read_text(encoding="utf-8").startswith("user_id,")


def test_empty_database_is_reported_as_an_error(tmp_path):
    empty = Settings(db_path=tmp_path / "empty.db", report_dir=tmp_path / "reports")
    with db.connect(empty.db_path) as conn:
        db.init_schema(conn)

    with pytest.raises(ValueError, match="No events"):
        detect(empty)


def test_thresholds_are_configurable_end_to_end(populated):
    strict = replace(
        populated, rules=replace(populated.rules, max_events_per_hour=10_000, off_hours_ratio=0.99)
    )
    result = detect(strict)
    assert result.findings.empty or "burst_activity" not in set(result.findings["rule"])
