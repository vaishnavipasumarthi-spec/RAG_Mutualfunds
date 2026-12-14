"""Unit and integration tests for the daily data refresh scheduler."""

from datetime import datetime
import json
from pathlib import Path
import shutil

from config.settings import RAW_DATA_DIR
from ingestion.fetcher import AntiBotChallengeError
from phase2.store import ExactSchemeStore
from scheduler.daily_refresh import (
    load_refresh_status,
    run_daily_refresh,
    seconds_until_next_run,
)


def test_seconds_until_next_run_calculations() -> None:
    morning = datetime(2026, 12, 14, 5, 30, 0)
    assert seconds_until_next_run(hour=6, minute=0, now=morning) == 1800.0

    evening = datetime(2026, 12, 14, 18, 0, 0)
    assert seconds_until_next_run(hour=6, minute=0, now=evening) == 12 * 3600.0


def test_daily_refresh_preserves_snapshots_when_live_blocked(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    db_path = tmp_path / "index.db"
    vec_dir = tmp_path / "vector_db"
    status_path = processed_dir / "refresh_status.json"

    shutil.copytree(RAW_DATA_DIR, raw_dir)

    def blocked_fetch(doc_id, url, allowed_domains, **kwargs):
        raise AntiBotChallengeError(f"Blocked at {url}")

    report = run_daily_refresh(
        prefer_live=True,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        index_db_path=db_path,
        vector_dir=vec_dir,
        status_path=status_path,
        fetch_fn=blocked_fetch,
    )

    assert report.status == "ok"
    assert report.schemes_updated == 10
    assert report.general_updated == 3
    assert report.chunks_indexed > 200
    assert len(report.snapshot_fallbacks) == 13
    assert not report.failed
    assert status_path.exists()

    loaded = load_refresh_status(status_path)
    assert loaded is not None
    assert loaded["schemes_updated"] == 10

    store = ExactSchemeStore(db_path=db_path)
    assert len(store.list_schemes()) == 10
    assert (processed_dir / "schemes" / "axis-multicap-fund-direct-growth.json").exists()
    assert json.loads((processed_dir / "schemes.json").read_text(encoding="utf-8"))
