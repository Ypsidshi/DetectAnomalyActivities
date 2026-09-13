"""Pipeline orchestration: ingest -> features -> rules + model -> report."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from . import db
from . import features as features_mod
from . import model as model_mod
from . import rules as rules_mod
from .config import Settings
from .generate import generate_dataset

logger = logging.getLogger(__name__)

RULE_WEIGHT = 0.5
MODEL_WEIGHT = 0.5


@dataclass
class DetectionResult:
    """Everything a run produces, ready to be rendered or serialised."""

    scored_users: pd.DataFrame
    findings: pd.DataFrame
    metrics: dict[str, Any] | None
    stats: dict[str, Any]
    settings: Settings

    @property
    def flagged(self) -> pd.DataFrame:
        return self.scored_users[self.scored_users["flagged"]]

    def top(self, n: int) -> pd.DataFrame:
        return self.scored_users.head(n)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "settings": self.settings.as_dict(),
            "stats": self.stats,
            "metrics": self.metrics,
            "flagged_users": self.flagged.to_dict(orient="records"),
            "findings": self.findings.assign(value=lambda d: d["value"].astype(float)).to_dict(
                orient="records"
            ),
        }


def populate_database(settings: Settings) -> dict[str, int]:
    """Regenerate the synthetic dataset and store it in SQLite."""
    users, events = generate_dataset(settings.generator)
    with db.connect(settings.db_path) as conn:
        db.reset(conn)
        n_users = db.write_users(conn, users)
        n_events = db.write_events(conn, events)
    return {"users": n_users, "events": n_events}


def _combine(scores: pd.DataFrame, rule_summary: pd.DataFrame) -> pd.DataFrame:
    """Blend the model score with the number of rules triggered."""
    combined = scores.merge(rule_summary, on="user_id", how="left")
    combined["rules_fired"] = combined["rules_fired"].fillna(0).astype(int)
    combined["rules"] = combined["rules"].fillna("")

    rule_component = combined["rules_fired"] / len(rules_mod.ALL_RULES)
    combined["risk_score"] = (
        MODEL_WEIGHT * combined["anomaly_score"] + RULE_WEIGHT * rule_component
    ).round(4)
    combined["flagged"] = combined["ml_flag"] | (combined["rules_fired"] > 0)

    return combined.sort_values(["risk_score", "anomaly_score"], ascending=False).reset_index(
        drop=True
    )


def _evaluate(scored: pd.DataFrame, labels: pd.DataFrame) -> dict[str, Any] | None:
    """Score the detector against the generator's ground truth."""
    if labels.empty:
        return None

    merged = scored.merge(labels, on="user_id", how="inner")
    if merged.empty or merged["is_anomalous"].nunique() < 2:
        return None

    truth = merged["is_anomalous"].astype(bool)
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, merged["flagged"], average="binary", zero_division=0
    )

    detected = merged[truth & merged["flagged"]]["profile"].value_counts().to_dict()
    missed = merged[truth & ~merged["flagged"]][["user_id", "profile"]].to_dict(orient="records")

    return {
        "labelled_users": int(len(merged)),
        "true_anomalies": int(truth.sum()),
        "flagged": int(merged["flagged"].sum()),
        "precision": round(float(precision), 3),
        "recall": round(float(recall), 3),
        "f1": round(float(f1), 3),
        "roc_auc": round(float(roc_auc_score(truth, merged["risk_score"])), 3),
        "detected_by_profile": detected,
        "missed_users": missed,
    }


def detect(settings: Settings) -> DetectionResult:
    """Run detection over whatever is currently stored in the database."""
    with db.connect(settings.db_path) as conn:
        events = db.read_events(conn)
        labels = db.read_labels(conn)

    enriched = features_mod.enrich_events(events, settings.rules)
    user_features = features_mod.build_user_features(enriched)

    findings = rules_mod.apply_rules(enriched, settings.rules)
    rule_summary = rules_mod.summarise(findings)
    scores = model_mod.score_users(user_features, settings.model)

    scored_users = _combine(scores, rule_summary).merge(user_features, on="user_id", how="left")

    stats = {
        "events": int(len(enriched)),
        "users": int(user_features["user_id"].nunique()),
        "period_start": enriched["timestamp"].min().isoformat(timespec="seconds"),
        "period_end": enriched["timestamp"].max().isoformat(timespec="seconds"),
        "flagged_users": int(scored_users["flagged"].sum()),
        "rule_findings": int(len(findings)),
    }

    return DetectionResult(
        scored_users=scored_users,
        findings=findings,
        metrics=_evaluate(scored_users, labels),
        stats=stats,
        settings=settings,
    )
