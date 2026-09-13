"""Rendering of detection results: console summary and a JSON artefact."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .pipeline import DetectionResult

logger = logging.getLogger(__name__)

TOP_COLUMNS = [
    "user_id",
    "risk_score",
    "anomaly_score",
    "rules_fired",
    "total_events",
    "night_ratio",
    "unique_ips",
    "rules",
]


def _section(title: str) -> str:
    return f"\n{title}\n{'-' * len(title)}"


def render_console(result: DetectionResult) -> str:
    """Human-readable summary of a run."""
    stats = result.stats
    lines = [
        _section("Dataset"),
        f"events           : {stats['events']:,}",
        f"users            : {stats['users']}",
        f"period           : {stats['period_start']} .. {stats['period_end']}",
        _section(f"Top {result.settings.top_n} users by risk score"),
    ]

    top = result.top(result.settings.top_n).copy()
    top["night_ratio"] = top["night_ratio"].round(2)
    lines.append(top[TOP_COLUMNS].to_string(index=False))

    if not result.findings.empty:
        lines.append(_section("Rule findings"))
        for rule, group in result.findings.groupby("rule"):
            lines.append(f"[{rule}] {len(group)} user(s)")
            for row in group.itertuples():
                lines.append(f"    {row.user_id}: {row.detail}")

    metrics = result.metrics
    if metrics:
        lines += [
            _section("Quality against ground truth"),
            f"true anomalies   : {metrics['true_anomalies']} of {metrics['labelled_users']} users",
            f"flagged          : {metrics['flagged']}",
            f"precision        : {metrics['precision']}",
            f"recall           : {metrics['recall']}",
            f"f1               : {metrics['f1']}",
            f"roc_auc          : {metrics['roc_auc']}",
        ]
        if metrics["missed_users"]:
            missed = ", ".join(f"{m['user_id']} ({m['profile']})" for m in metrics["missed_users"])
            lines.append(f"missed           : {missed}")

    return "\n".join(lines)


def write_json(result: DetectionResult, report_dir: Path) -> Path:
    """Persist the full result; the file is the hand-off to any downstream job."""
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = report_dir / f"anomaly_report_{stamp}.json"
    path.write_text(json.dumps(result.to_dict(), indent=2, default=str), encoding="utf-8")
    logger.info("Report written to %s", path)
    return path


def write_csv(result: DetectionResult, report_dir: Path) -> Path:
    """Flat per-user scores, convenient for a BI tool or a spreadsheet."""
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / "user_scores.csv"
    result.scored_users.to_csv(path, index=False)
    return path


def to_frame(result: DetectionResult) -> pd.DataFrame:
    """Flagged users only, ordered by risk."""
    return result.flagged[TOP_COLUMNS].reset_index(drop=True)
