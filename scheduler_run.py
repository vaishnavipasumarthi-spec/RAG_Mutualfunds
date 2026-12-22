"""CLI entrypoint for the daily Phase 1 + Phase 2 data refresh scheduler."""

from __future__ import annotations

import argparse
import sys
from typing import List

from scheduler.daily_refresh import (
    run_daily_daemon,
    run_daily_refresh,
    verify_refreshed_data,
)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run or schedule daily mutual fund data refresh (Phase 1 + Phase 2)."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--run-once",
        action="store_true",
        help="Execute one refresh cycle immediately and exit (default).",
    )
    mode.add_argument(
        "--daemon",
        action="store_true",
        help="Keep running and execute daily at --hour:--minute local time.",
    )
    parser.add_argument("--hour", type=int, default=6, help="Daily run hour (0-23, default 6).")
    parser.add_argument("--minute", type=int, default=0, help="Daily run minute (0-59, default 0).")
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Skip live HTTP fetch and refresh directly from data/raw/ snapshots.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run headless schema, anti-performance, and SQLite index integrity checks after refresh.",
    )
    args = parser.parse_args(argv)

    prefer_live = not args.local_only
    if args.daemon:
        return run_daily_daemon(
            hour=args.hour,
            minute=args.minute,
            prefer_live=prefer_live,
            run_immediately=True,
        )

    report = run_daily_refresh(prefer_live=prefer_live)
    print("=== Daily Data Refresh Summary ===")
    print(f"Status             : {report.status}")
    print(f"Last run (UTC)     : {report.last_run_at}")
    print(f"Schemes updated    : {report.schemes_updated}")
    print(f"AMFI NAVs updated  : {report.amfi_navs_updated}")
    print(f"General docs       : {report.general_updated}")
    print(f"Chunks indexed     : {report.chunks_indexed}")
    print(f"Live fetched       : {len(report.live_fetched)}")
    print(f"Snapshot fallbacks : {len(report.snapshot_fallbacks)}")
    if report.failed:
        print(f"Failed             : {report.failed}")
        return 1

    if args.verify:
        errors = verify_refreshed_data()
        if errors:
            print("Data verification FAILED:")
            for err in errors:
                print(f"  - {err}")
            return 1
        print("Verification       : PASSED (all 10 schemes + 3 general FAQs + SQLite index valid)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
