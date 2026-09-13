"""Configuration for the detection pipeline.

Every threshold that used to be hard-coded in the prototype lives here, so the
same code can be tuned per environment without touching the logic.
Values can be overridden through environment variables (``ADA_*``) or CLI flags.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("logs.db")
DEFAULT_REPORT_DIR = Path("reports")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw else default


@dataclass(frozen=True)
class GeneratorConfig:
    """Parameters of the synthetic log generator."""

    n_users: int = 60
    n_anomalous_users: int = 8
    period_days: int = 30
    events_per_user_per_day: int = 18
    seed: int = 42


@dataclass(frozen=True)
class RulesConfig:
    """Thresholds of the rule-based detectors."""

    # Rule 1: burst of activity inside a single hour.
    max_events_per_hour: int = 50
    # Rule 2: share of events outside working hours / on weekends.
    off_hours_ratio: float = 0.30
    min_events_for_ratio: int = 30
    # Rule 3: IP addresses never seen during the baseline window.
    baseline_days: int = 14
    min_new_ip_events: int = 5
    # Rule 4: mass deletion within one day.
    max_deletes_per_day: int = 20

    # Working hours are [work_start, work_end); anything else counts as night.
    work_start_hour: int = 8
    work_end_hour: int = 20


@dataclass(frozen=True)
class ModelConfig:
    """IsolationForest hyper-parameters."""

    contamination: float = 0.1
    n_estimators: int = 200
    random_state: int = 42


@dataclass(frozen=True)
class Settings:
    """Top-level settings object passed through the pipeline."""

    db_path: Path = DEFAULT_DB_PATH
    report_dir: Path = DEFAULT_REPORT_DIR
    top_n: int = 15
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    rules: RulesConfig = field(default_factory=RulesConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from ``ADA_*`` environment variables."""
        return cls(
            db_path=Path(os.getenv("ADA_DB_PATH", str(DEFAULT_DB_PATH))),
            report_dir=Path(os.getenv("ADA_REPORT_DIR", str(DEFAULT_REPORT_DIR))),
            top_n=_env_int("ADA_TOP_N", 15),
            generator=GeneratorConfig(
                n_users=_env_int("ADA_N_USERS", 60),
                n_anomalous_users=_env_int("ADA_N_ANOMALOUS_USERS", 8),
                period_days=_env_int("ADA_PERIOD_DAYS", 30),
                events_per_user_per_day=_env_int("ADA_EVENTS_PER_USER_PER_DAY", 18),
                seed=_env_int("ADA_SEED", 42),
            ),
            rules=RulesConfig(
                max_events_per_hour=_env_int("ADA_MAX_EVENTS_PER_HOUR", 50),
                off_hours_ratio=_env_float("ADA_OFF_HOURS_RATIO", 0.30),
                baseline_days=_env_int("ADA_BASELINE_DAYS", 14),
                max_deletes_per_day=_env_int("ADA_MAX_DELETES_PER_DAY", 20),
            ),
            model=ModelConfig(
                contamination=_env_float("ADA_CONTAMINATION", 0.1),
                random_state=_env_int("ADA_SEED", 42),
            ),
        )

    def as_dict(self) -> dict[str, Any]:
        """JSON-serialisable view, embedded into every report."""
        data = asdict(self)
        data["db_path"] = str(self.db_path)
        data["report_dir"] = str(self.report_dir)
        return data
