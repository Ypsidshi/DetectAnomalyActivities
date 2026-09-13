from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import pytest

from anomaly_detection.config import RulesConfig
from anomaly_detection.features import enrich_events

ANCHOR = datetime(2025, 1, 6, 10, 0, 0)  # a Monday


@pytest.fixture
def rules_config() -> RulesConfig:
    return RulesConfig()


def make_events(rows: list[dict]) -> pd.DataFrame:
    """Build an events frame from partial dicts, filling sensible defaults."""
    defaults = {"user_id": "u000", "action_type": "open", "file_id": "file_0001", "ip": "10.0.0.1"}
    return pd.DataFrame([{**defaults, **row} for row in rows])


def events_for(
    user_id: str,
    count: int,
    start: datetime,
    step: timedelta = timedelta(minutes=1),
    **overrides,
) -> list[dict]:
    """``count`` evenly spaced events for one user."""
    return [{"user_id": user_id, "timestamp": start + step * i, **overrides} for i in range(count)]


@pytest.fixture
def enrich(rules_config):
    def _enrich(rows: list[dict]) -> pd.DataFrame:
        return enrich_events(make_events(rows), rules_config)

    return _enrich
