from __future__ import annotations

import pytest

from anomaly_detection.cli import main


@pytest.fixture(autouse=True)
def small_dataset(monkeypatch):
    monkeypatch.setenv("ADA_N_USERS", "20")
    monkeypatch.setenv("ADA_N_ANOMALOUS_USERS", "4")
    monkeypatch.setenv("ADA_PERIOD_DAYS", "20")


def test_run_generates_detects_and_writes_reports(tmp_path, capsys):
    db_path = tmp_path / "logs.db"
    reports = tmp_path / "reports"

    assert main(["--db", str(db_path), "--report-dir", str(reports), "--top", "5", "run"]) == 0

    out = capsys.readouterr().out
    assert "Generated" in out
    assert "Top 5 users by risk score" in out
    assert db_path.exists()
    assert list(reports.glob("anomaly_report_*.json"))
    assert (reports / "user_scores.csv").exists()


def test_detect_without_data_exits_with_a_hint(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["--db", str(tmp_path / "missing.db"), "detect"])
    assert "generate" in str(exc.value)


def test_no_report_keeps_the_directory_untouched(tmp_path, capsys):
    reports = tmp_path / "reports"
    main(["--db", str(tmp_path / "logs.db"), "--report-dir", str(reports), "run", "--no-report"])

    assert not reports.exists()
    assert "Reports:" not in capsys.readouterr().out
