"""Rule-based detectors.

These encode what a security analyst would check by hand. They are cheap,
explainable and independent of the model, which makes them a good sanity check
on whatever IsolationForest decides.

Every detector returns a long-format frame: ``user_id | rule | value | detail``.
"""

from __future__ import annotations

import logging
from datetime import timedelta

import pandas as pd

from .config import RulesConfig

logger = logging.getLogger(__name__)

RULE_COLUMNS = ["user_id", "rule", "value", "detail"]

RULE_BURST = "burst_activity"
RULE_OFF_HOURS = "off_hours_activity"
RULE_NEW_IP = "new_ip_after_baseline"
RULE_MASS_DELETE = "mass_deletion"

ALL_RULES = (RULE_BURST, RULE_OFF_HOURS, RULE_NEW_IP, RULE_MASS_DELETE)


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=RULE_COLUMNS)


def burst_activity(enriched: pd.DataFrame, config: RulesConfig) -> pd.DataFrame:
    """More than ``max_events_per_hour`` actions inside a single clock hour."""
    per_hour = enriched.groupby(["user_id", "hour_bucket"]).size().reset_index(name="events")
    hits = per_hour[per_hour["events"] > config.max_events_per_hour]
    if hits.empty:
        return _empty()

    peak = hits.sort_values("events", ascending=False).drop_duplicates("user_id")
    return pd.DataFrame(
        {
            "user_id": peak["user_id"].to_numpy(),
            "rule": RULE_BURST,
            "value": peak["events"].to_numpy(),
            "detail": [
                f"{events} events within the hour starting {bucket:%Y-%m-%d %H:%M}"
                for events, bucket in zip(peak["events"], peak["hour_bucket"], strict=True)
            ],
        }
    )


def off_hours_activity(enriched: pd.DataFrame, config: RulesConfig) -> pd.DataFrame:
    """A large share of the activity happens at night or on weekends."""
    stats = enriched.groupby("user_id").agg(
        total=("is_off_hours", "size"), off_hours=("is_off_hours", "sum")
    )
    stats["ratio"] = stats["off_hours"] / stats["total"]
    hits = stats[
        (stats["total"] >= config.min_events_for_ratio) & (stats["ratio"] > config.off_hours_ratio)
    ]
    if hits.empty:
        return _empty()

    return pd.DataFrame(
        {
            "user_id": hits.index.to_numpy(),
            "rule": RULE_OFF_HOURS,
            "value": hits["ratio"].round(3).to_numpy(),
            "detail": [
                f"{ratio:.0%} of {total} events outside working hours"
                for ratio, total in zip(hits["ratio"], hits["total"], strict=True)
            ],
        }
    )


def new_ip_after_baseline(enriched: pd.DataFrame, config: RulesConfig) -> pd.DataFrame:
    """Addresses that never appeared during the user's own baseline window.

    The baseline is per user rather than global, so a recently onboarded
    employee is not flagged simply for having no history.
    """
    df = enriched[["user_id", "timestamp", "ip"]].copy()
    first_seen = df.groupby("user_id")["timestamp"].transform("min")
    df["in_baseline"] = df["timestamp"] < first_seen + timedelta(days=config.baseline_days)

    baseline_ips = df[df["in_baseline"]].groupby("user_id")["ip"].apply(set).rename("baseline_ips")
    after = df[~df["in_baseline"]].join(baseline_ips, on="user_id")
    if after.empty:
        return _empty()

    after["baseline_ips"] = after["baseline_ips"].apply(
        lambda s: s if isinstance(s, set) else set()
    )
    after["is_new"] = [
        ip not in known for ip, known in zip(after["ip"], after["baseline_ips"], strict=True)
    ]

    novel = after[after["is_new"]]
    if novel.empty:
        return _empty()

    stats = novel.groupby("user_id").agg(events=("ip", "size"), distinct=("ip", "nunique"))
    hits = stats[stats["events"] >= config.min_new_ip_events]
    if hits.empty:
        return _empty()

    return pd.DataFrame(
        {
            "user_id": hits.index.to_numpy(),
            "rule": RULE_NEW_IP,
            "value": hits["events"].to_numpy(),
            "detail": [
                f"{events} events from {distinct} address(es) unseen in the first "
                f"{config.baseline_days} days"
                for events, distinct in zip(hits["events"], hits["distinct"], strict=True)
            ],
        }
    )


def mass_deletion(enriched: pd.DataFrame, config: RulesConfig) -> pd.DataFrame:
    """An unusual number of deletions concentrated in a single day."""
    deletes = enriched[enriched["action_type"] == "delete"]
    if deletes.empty:
        return _empty()

    per_day = deletes.groupby(["user_id", "date"]).size().reset_index(name="deletes")
    hits = per_day[per_day["deletes"] > config.max_deletes_per_day]
    if hits.empty:
        return _empty()

    peak = hits.sort_values("deletes", ascending=False).drop_duplicates("user_id")
    return pd.DataFrame(
        {
            "user_id": peak["user_id"].to_numpy(),
            "rule": RULE_MASS_DELETE,
            "value": peak["deletes"].to_numpy(),
            "detail": [
                f"{deletes_count} files deleted on {day:%Y-%m-%d}"
                for deletes_count, day in zip(peak["deletes"], peak["date"], strict=True)
            ],
        }
    )


DETECTORS = (burst_activity, off_hours_activity, new_ip_after_baseline, mass_deletion)


def apply_rules(enriched: pd.DataFrame, config: RulesConfig) -> pd.DataFrame:
    """Run every detector and concatenate the findings."""
    findings = [detector(enriched, config) for detector in DETECTORS]
    result = (
        pd.concat([f for f in findings if not f.empty], ignore_index=True)
        if any(not f.empty for f in findings)
        else _empty()
    )

    logger.info(
        "Rules produced %d finding(s) for %d user(s)", len(result), result["user_id"].nunique()
    )
    return result


def summarise(findings: pd.DataFrame) -> pd.DataFrame:
    """Collapse findings to one row per user: how many rules fired and which."""
    if findings.empty:
        return pd.DataFrame(columns=["user_id", "rules_fired", "rules"])

    grouped = findings.groupby("user_id")["rule"]
    return pd.DataFrame(
        {
            "user_id": grouped.nunique().index,
            "rules_fired": grouped.nunique().to_numpy(),
            "rules": grouped.apply(lambda s: ", ".join(sorted(set(s)))).to_numpy(),
        }
    )
