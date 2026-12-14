"""Tests for Phase 5 golden factual and adversarial evaluation suite."""

from pathlib import Path

from phase5.run_eval import run_evaluation


def test_phase5_golden_and_adversarial_suite(tmp_path: Path) -> None:
    report_path = tmp_path / "phase5_report.json"
    report = run_evaluation(report_path=report_path)

    assert report_path.exists()
    assert report["total_cases"] >= 34
    assert report["failed_cases"] == 0, f"Failures: {[r for r in report['results'] if not r['passed']]}"
    assert report["pass_rate"] == 100.0
