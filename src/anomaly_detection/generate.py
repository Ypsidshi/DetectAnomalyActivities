"""Synthetic generator of file-access logs with known ground truth.

Real audit logs cannot be published, so the demo dataset is generated here.
Every user gets a behavioural profile; anomalous profiles are recorded in the
``users`` table, which lets the pipeline be measured (precision / recall)
instead of merely "printing something suspicious".
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .config import GeneratorConfig

logger = logging.getLogger(__name__)

DEPARTMENTS = ("finance", "engineering", "sales", "hr", "support")

ACTION_TYPES = ("open", "edit", "create", "close", "download", "delete", "share")
ACTION_WEIGHTS = (0.38, 0.24, 0.10, 0.12, 0.08, 0.05, 0.03)

PROFILE_NORMAL = "normal"
PROFILE_EXFILTRATION = "exfiltration"
PROFILE_NIGHT_OWL = "night_owl"
PROFILE_IP_HOPPER = "ip_hopper"
PROFILE_MASS_DELETER = "mass_deleter"
ANOMALOUS_PROFILES = (
    PROFILE_EXFILTRATION,
    PROFILE_NIGHT_OWL,
    PROFILE_IP_HOPPER,
    PROFILE_MASS_DELETER,
)

N_FILES = 800
EVENT_COLUMNS = ["user_id", "action_type", "file_id", "timestamp", "ip"]


def _external_ip(rng: np.random.Generator) -> str:
    """An address outside the corporate 10.0.0.0/8 range."""
    octets = (
        rng.integers(41, 213),
        rng.integers(0, 256),
        rng.integers(0, 256),
        rng.integers(1, 255),
    )
    return ".".join(str(octet) for octet in octets)


def build_users(config: GeneratorConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Create the user directory and assign behavioural profiles."""
    n_anomalous = min(config.n_anomalous_users, config.n_users)
    profiles = [PROFILE_NORMAL] * (config.n_users - n_anomalous)
    profiles += [ANOMALOUS_PROFILES[i % len(ANOMALOUS_PROFILES)] for i in range(n_anomalous)]
    rng.shuffle(profiles)

    rows = []
    for idx, profile in enumerate(profiles):
        department = DEPARTMENTS[idx % len(DEPARTMENTS)]
        rows.append(
            {
                "user_id": f"u{idx:03d}",
                "department": department,
                "home_ip": f"10.0.{DEPARTMENTS.index(department)}.{idx + 10}",
                "profile": profile,
                "is_anomalous": int(profile != PROFILE_NORMAL),
            }
        )
    return pd.DataFrame(rows)


def _daily_event_count(rng: np.random.Generator, base: int, is_weekend: bool) -> int:
    """Weekdays carry the bulk of the activity; weekends are mostly idle."""
    lam = base * 0.06 if is_weekend else base
    return int(rng.poisson(lam))


def _working_hours(rng: np.random.Generator, size: int) -> np.ndarray:
    """Hours concentrated around midday, clipped to the working window."""
    return np.clip(rng.normal(13.0, 2.4, size), 8, 19.99)


def _night_hours(rng: np.random.Generator, size: int) -> np.ndarray:
    """Late-evening / early-morning hours, wrapped into [0, 24)."""
    return rng.normal(1.5, 2.0, size) % 24


def _timestamps(day: datetime, hours: np.ndarray) -> list[datetime]:
    return [day + timedelta(hours=float(h)) for h in hours]


def _regular_events(
    user: pd.Series,
    config: GeneratorConfig,
    rng: np.random.Generator,
    start_day: datetime,
    secondary_ip: str | None,
    hop_pool: list[str] | None = None,
) -> list[tuple]:
    """Day-by-day baseline activity shared by every profile."""
    events: list[tuple] = []
    night_share = 0.75 if user["profile"] == PROFILE_NIGHT_OWL else 0.03
    hop_from_day = config.period_days // 2 if user["profile"] == PROFILE_IP_HOPPER else None

    for day_offset in range(config.period_days):
        day = start_day + timedelta(days=day_offset)
        is_weekend = day.weekday() >= 5
        # A night owl also works on weekends, which is part of the signal.
        if user["profile"] == PROFILE_NIGHT_OWL and is_weekend:
            is_weekend = bool(rng.random() < 0.5)

        n_events = _daily_event_count(rng, config.events_per_user_per_day, is_weekend)
        if n_events == 0:
            continue

        n_night = int(rng.binomial(n_events, night_share))
        hours = np.concatenate(
            [_night_hours(rng, n_night), _working_hours(rng, n_events - n_night)]
        )
        actions = rng.choice(ACTION_TYPES, size=n_events, p=ACTION_WEIGHTS)
        files = rng.integers(1, N_FILES, size=n_events)

        if hop_from_day is not None and hop_pool and day_offset >= hop_from_day:
            # A real attacker reuses a handful of hosts rather than a fresh IP
            # per request, so the pool is small on purpose.
            ips = [
                str(rng.choice(hop_pool)) if rng.random() < 0.6 else user["home_ip"]
                for _ in range(n_events)
            ]
        elif secondary_ip is not None:
            ips = [
                secondary_ip if rng.random() < 0.35 else user["home_ip"] for _ in range(n_events)
            ]
        else:
            ips = [user["home_ip"]] * n_events

        for ts, action, file_no, ip in zip(
            _timestamps(day, hours), actions, files, ips, strict=True
        ):
            events.append((user["user_id"], str(action), f"file_{file_no:04d}", ts, ip))

    return events


def _exfiltration_burst(
    user: pd.Series, config: GeneratorConfig, rng: np.random.Generator, start_day: datetime
) -> list[tuple]:
    """A single night with hundreds of downloads inside one hour."""
    burst_day = start_day + timedelta(
        days=int(rng.integers(config.period_days - 7, config.period_days))
    )
    burst_start = burst_day + timedelta(hours=float(rng.integers(1, 4)))
    n_events = int(rng.integers(180, 320))

    offsets = np.sort(rng.uniform(0, 55, n_events))
    actions = rng.choice(("download", "open", "share"), size=n_events, p=(0.75, 0.2, 0.05))
    files = rng.integers(1, N_FILES, size=n_events)
    ip = _external_ip(rng)

    return [
        (
            user["user_id"],
            str(action),
            f"file_{file_no:04d}",
            burst_start + timedelta(minutes=float(offset)),
            ip,
        )
        for offset, action, file_no in zip(offsets, actions, files, strict=True)
    ]


def _mass_deletion_burst(
    user: pd.Series, config: GeneratorConfig, rng: np.random.Generator, start_day: datetime
) -> list[tuple]:
    """A working-hours clean-up of several dozen files in one day.

    Deliberately slow and in-hours: only the deletion rule and the model can
    see it, the burst and off-hours rules cannot.
    """
    day = start_day + timedelta(days=int(rng.integers(config.period_days // 2, config.period_days)))
    n_events = int(rng.integers(35, 70))
    hours = _working_hours(rng, n_events)
    files = rng.integers(1, N_FILES, size=n_events)

    return [
        (user["user_id"], "delete", f"file_{file_no:04d}", ts, user["home_ip"])
        for ts, file_no in zip(_timestamps(day, np.sort(hours)), files, strict=True)
    ]


def generate_dataset(
    config: GeneratorConfig, reference_time: datetime | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate ``(users, events)``; identical for a given seed and reference time."""
    rng = np.random.default_rng(config.seed)
    reference_time = reference_time or datetime.now()
    start_day = (reference_time - timedelta(days=config.period_days)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )

    users = build_users(config, rng)
    # A minority of normal users legitimately works from a second office address.
    secondary_ips = {
        row["user_id"]: f"10.0.9.{idx + 10}"
        for idx, row in users.iterrows()
        if row["profile"] == PROFILE_NORMAL and rng.random() < 0.15
    }

    rows: list[tuple] = []
    for _, user in users.iterrows():
        hop_pool = (
            [_external_ip(rng) for _ in range(int(rng.integers(3, 6)))]
            if user["profile"] == PROFILE_IP_HOPPER
            else None
        )
        rows.extend(
            _regular_events(
                user, config, rng, start_day, secondary_ips.get(user["user_id"]), hop_pool
            )
        )
        if user["profile"] == PROFILE_EXFILTRATION:
            rows.extend(_exfiltration_burst(user, config, rng, start_day))
        elif user["profile"] == PROFILE_MASS_DELETER:
            rows.extend(_mass_deletion_burst(user, config, rng, start_day))

    events = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    events = events.sort_values("timestamp").reset_index(drop=True)
    events["timestamp"] = events["timestamp"].apply(lambda ts: ts.isoformat(timespec="seconds"))

    logger.info(
        "Generated %d events for %d users (%d anomalous) over %d days",
        len(events),
        len(users),
        int(users["is_anomalous"].sum()),
        config.period_days,
    )
    return users, events
