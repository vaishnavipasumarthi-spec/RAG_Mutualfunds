"""Unit and integration tests for the daily data refresh scheduler."""

from datetime import datetime
import json
from pathlib import Path
import shutil

from config.settings import RAW_DATA_DIR, load_sources_registry
from ingestion.amfi_nav import parse_amfi_navall
from ingestion.fetcher import AntiBotChallengeError
from phase2.store import ExactSchemeStore
from scheduler.daily_refresh import (
    load_refresh_status,
    run_daily_refresh,
    seconds_until_next_run,
    verify_refreshed_data,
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
        amfi_fetch_fn=lambda *args, **kwargs: {},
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


def test_amfi_nav_parser_and_overlay(tmp_path: Path) -> None:
    sample_navall = "\n".join(
        [
            "Scheme Code;ISIN Div Payout/ ISIN Growth;ISIN Div Reinvestment;Scheme Name;Plan;Option;Net Asset Value;Date",
            "120586;INF109K016L0;-;ICICI Prudential Large Cap Fund;Direct Plan;Growth;126.21;16-Dec-2026",
            "149383;INF846K013E0;-;Axis Multicap Fund;Direct Plan;Growth Option;22.39;16-Dec-2026",
        ]
    )
    entries = parse_amfi_navall(sample_navall, scraped_at="2026-12-17")
    assert entries["120586"].formatted_nav == "₹126.21 (as on 16 Dec 2026)"
    assert entries["149383"].formatted_nav == "₹22.39 (as on 16 Dec 2026)"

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
        amfi_fetch_fn=lambda *args, **kwargs: entries,
    )
    assert report.amfi_navs_updated == 2
    store = ExactSchemeStore(db_path=db_path)
    icici = store.get_scheme("icici-prudential-large-cap-fund-direct-plan-growth")
    assert icici is not None
    assert icici.nav == "₹126.21 (as on 16 Dec 2026)"
    assert icici.scraped_at == "2026-12-17"
    assert verify_refreshed_data(processed_dir=processed_dir, index_db_path=db_path) == []
