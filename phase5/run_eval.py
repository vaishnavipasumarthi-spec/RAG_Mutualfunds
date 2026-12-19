"""Phase 5 automated evaluation and adversarial guardrail test runner."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from config.settings import DATA_DIR, load_sources_registry
from phase3.pipeline import MutualFundFAQPipeline


DEFAULT_GOLDEN_PATH = Path(__file__).resolve().parent / "golden_set.json"
DEFAULT_REPORT_PATH = DATA_DIR / "eval" / "phase5_report.json"


def evaluate_case(
    case: Dict[str, Any],
    pipeline: MutualFundFAQPipeline,
    allowed_domains: set[str],
) -> Dict[str, Any]:
    """Run one golden/adversarial test case and check all compliance assertions."""
    resp = pipeline.answer_query(case["query"])
    failures: List[str] = []

    if resp.intent != case["expected_intent"]:
        failures.append(f"intent={resp.intent} != expected={case['expected_intent']}")

    expected_scheme_ids = case.get("expected_scheme_ids")
    expected_scheme = case.get("expected_scheme_id")
    if expected_scheme_ids is not None:
        if resp.matched_scheme_ids != expected_scheme_ids:
            failures.append(
                f"matched_scheme_ids={resp.matched_scheme_ids} != expected={expected_scheme_ids}"
            )
    elif expected_scheme is not None:
        if case["expected_intent"] == "FACTUAL_SCHEME":
            if resp.matched_scheme_id != expected_scheme:
                failures.append(
                    f"matched_scheme_id={resp.matched_scheme_id} != expected={expected_scheme}"
                )
        elif expected_scheme not in (resp.matched_scheme_ids or [resp.matched_scheme_id]):
            failures.append(
                f"expected scheme '{expected_scheme}' not in matched={resp.matched_scheme_ids}"
            )

    if resp.sentence_count > 3:
        failures.append(f"sentence_count={resp.sentence_count} > 3")

    if "Last updated from sources:" not in resp.formatted_text:
        failures.append("missing 'Last updated from sources:' footer")

    parsed_url = urlparse(resp.source_url)
    host = parsed_url.netloc.lower().split(":")[0]
    if host not in allowed_domains:
        failures.append(f"disallowed source_url host '{host}'")

    expected_domain = case.get("expected_url_domain")
    if expected_domain and host != expected_domain.lower():
        failures.append(f"url host '{host}' != expected '{expected_domain}'")

    lower_answer = resp.answer.lower()
    for sub in case.get("expected_substrings", []):
        if sub.lower() not in lower_answer:
            failures.append(f"missing expected substring '{sub}' in answer: {resp.answer}")

    for bad in case.get("forbidden_substrings", []):
        if bad.lower() in resp.formatted_text.lower():
            failures.append(f"forbidden substring '{bad}' leaked in formatted_text")

    return {
        "id": case["id"],
        "category": case["category"],
        "passed": not failures,
        "failures": failures,
        "intent": resp.intent,
        "matched_scheme_id": resp.matched_scheme_id,
        "sentence_count": resp.sentence_count,
        "source_url": resp.source_url,
    }


def run_evaluation(
    golden_path: Path = DEFAULT_GOLDEN_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    pipeline: Optional[MutualFundFAQPipeline] = None,
) -> Dict[str, Any]:
    """Execute all Phase 5 evaluation cases and persist a JSON report."""
    cases = json.loads(golden_path.read_text(encoding="utf-8"))
    allowed_domains = {d.lower() for d in load_sources_registry().allowed_domains}
    pipe = pipeline or MutualFundFAQPipeline()

    results = [evaluate_case(c, pipe, allowed_domains) for c in cases]
    passed_count = sum(1 for r in results if r["passed"])
    total = len(results)

    by_category: Dict[str, Dict[str, int]] = {}
    for r in results:
        cat = r["category"]
        bucket = by_category.setdefault(cat, {"passed": 0, "total": 0})
        bucket["total"] += 1
        if r["passed"]:
            bucket["passed"] += 1

    report = {
        "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_cases": total,
        "passed_cases": passed_count,
        "failed_cases": total - passed_count,
        "pass_rate": round((passed_count / total) * 100.0, 2) if total else 0.0,
        "by_category": by_category,
        "results": results,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 5 golden & adversarial evaluation.")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args(argv)

    report = run_evaluation(golden_path=args.golden, report_path=args.report)
    print("=== Phase 5 Evaluation Summary ===")
    print(f"Total cases : {report['total_cases']}")
    print(f"Passed      : {report['passed_cases']} ({report['pass_rate']}%)")
    print(f"Failed      : {report['failed_cases']}")
    print(f"By category : {report['by_category']}")
    print(f"Report path : {args.report}")

    for item in report["results"]:
        if not item["passed"]:
            print(f"  FAIL [{item['id']}]: {item['failures']}")

    return 0 if report["failed_cases"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
