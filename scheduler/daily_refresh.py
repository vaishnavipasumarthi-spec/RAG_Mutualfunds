"""Daily data refresh job and scheduler for Phase 1 scraping + Phase 2 re-indexing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, Field

from config.settings import (
    AppSettings,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    ensure_data_dirs,
    load_sources_registry,
)
from ingestion.fetcher import (
    AntiBotChallengeError,
    FetchedDocument,
    fetch_url,
    load_local_snapshot,
)
from ingestion.parser import (
    GeneralFAQRecord,
    SchemeFactRecord,
    parse_general_document,
    parse_scheme_document,
    write_processed_outputs,
)
from ingestion.sanitizer import sanitize_html
from phase2.chunker import build_all_chunks
from phase2.store import (
    DEFAULT_INDEX_DB_PATH,
    DEFAULT_VECTOR_DIR,
    ExactSchemeStore,
    LocalVectorStore,
)


DEFAULT_REFRESH_STATUS_PATH = PROCESSED_DATA_DIR / "refresh_status.json"


class RefreshReport(BaseModel):
    """Structured status report for a daily data refresh run."""

    last_run_at: str
    status: str
    prefer_live: bool
    schemes_updated: int
    general_updated: int
    chunks_indexed: int
    live_fetched: List[str] = Field(default_factory=list)
    snapshot_fallbacks: List[str] = Field(default_factory=list)
    failed: Dict[str, str] = Field(default_factory=dict)


def run_daily_refresh(
    prefer_live: bool = True,
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    index_db_path: Path = DEFAULT_INDEX_DB_PATH,
    vector_dir: Path = DEFAULT_VECTOR_DIR,
    status_path: Optional[Path] = None,
    fetch_fn: Callable[..., FetchedDocument] = fetch_url,
) -> RefreshReport:
    """Refresh Phase 1 data (live with snapshot fallback) and rebuild Phase 2 index."""
    ensure_data_dirs()
    registry = load_sources_registry()
    settings = AppSettings()

    schemes: List[SchemeFactRecord] = []
    general_faqs: List[GeneralFAQRecord] = []
    live_fetched: List[str] = []
    snapshot_fallbacks: List[str] = []
    failed: Dict[str, str] = {}

    def acquire(doc_id: str, url: str) -> Optional[FetchedDocument]:
        txt_snapshot = raw_dir / f"{doc_id}.txt"
        html_snapshot = raw_dir / f"{doc_id}.html"
        if prefer_live:
            try:
                doc = fetch_fn(
                    doc_id,
                    url,
                    registry.allowed_domains,
                    settings=settings,
                    raw_dir=raw_dir,
                )
                # Guard against empty JS/SPA shells overwriting verified .txt snapshots
                if len(sanitize_html(doc.html).clean_text.strip()) < 150 and txt_snapshot.exists():
                    if html_snapshot.exists():
                        html_snapshot.unlink()
                    raise ValueError(f"Live response for {doc_id} was an empty SPA shell.")
                live_fetched.append(doc_id)
                time.sleep(0.2)
                return doc
            except (AntiBotChallengeError, Exception) as exc:
                # Preserve existing verified local snapshot if live fetch is blocked/unavailable
                fallback = load_local_snapshot(
                    doc_id,
                    url,
                    registry.allowed_domains,
                    raw_dir=raw_dir,
                )
                if fallback is not None:
                    snapshot_fallbacks.append(doc_id)
                    return fallback
                failed[doc_id] = str(exc)
                return None

        local_doc = load_local_snapshot(
            doc_id,
            url,
            registry.allowed_domains,
            raw_dir=raw_dir,
        )
        if local_doc is not None:
            snapshot_fallbacks.append(doc_id)
            return local_doc
        failed[doc_id] = f"Missing local snapshot for {doc_id}"
        return None

    for scheme_cfg in registry.schemes:
        doc = acquire(scheme_cfg.scheme_id, scheme_cfg.url)
        if doc is None:
            continue
        sanitized = sanitize_html(doc.html)
        schemes.append(parse_scheme_document(scheme_cfg, doc, sanitized))

    for gen_cfg in registry.general_sources:
        doc = acquire(gen_cfg.doc_id, gen_cfg.url)
        if doc is None:
            continue
        sanitized = sanitize_html(doc.html)
        general_faqs.append(parse_general_document(gen_cfg, doc, sanitized))

    write_processed_outputs(schemes, general_faqs, output_dir=processed_dir)

    chunks = build_all_chunks(schemes, general_faqs)
    exact_store = ExactSchemeStore(db_path=index_db_path)
    exact_store.replace_all(schemes, chunks)
    vector_store = LocalVectorStore(vector_dir=vector_dir)
    vector_store.build_and_persist(chunks)

    overall_status = "ok" if not failed else ("partial" if schemes or general_faqs else "failed")
    report = RefreshReport(
        last_run_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        status=overall_status,
        prefer_live=prefer_live,
        schemes_updated=len(schemes),
        general_updated=len(general_faqs),
        chunks_indexed=len(chunks),
        live_fetched=live_fetched,
        snapshot_fallbacks=snapshot_fallbacks,
        failed=failed,
    )

    out_status_path = status_path or (processed_dir / "refresh_status.json")
    out_status_path.parent.mkdir(parents=True, exist_ok=True)
    out_status_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def load_refresh_status(status_path: Path = DEFAULT_REFRESH_STATUS_PATH) -> Optional[Dict[str, Any]]:
    """Load the latest daily refresh status JSON if present."""
    if not status_path.exists():
        return None
    try:
        return json.loads(status_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def seconds_until_next_run(
    hour: int = 6,
    minute: int = 0,
    now: Optional[datetime] = None,
) -> float:
    """Compute seconds remaining until the next daily occurrence of HH:MM local time."""
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError("hour must be 0..23 and minute must be 0..59")
    current = now or datetime.now()
    target = current.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= current:
        target += timedelta(days=1)
    return (target - current).total_seconds()


def run_daily_daemon(
    hour: int = 6,
    minute: int = 0,
    prefer_live: bool = True,
    run_immediately: bool = True,
    max_runs: Optional[int] = None,
    stop_event: Optional[threading.Event] = None,
) -> int:
    """Run the daily refresh job continuously at HH:MM local time."""
    stopper = stop_event or threading.Event()
    runs = 0

    if run_immediately:
        report = run_daily_refresh(prefer_live=prefer_live)
        runs += 1
        print(
            f"[{report.last_run_at}] Refresh status={report.status} "
            f"schemes={report.schemes_updated} chunks={report.chunks_indexed}"
        )
        if max_runs is not None and runs >= max_runs:
            return 0

    while not stopper.is_set():
        wait_sec = seconds_until_next_run(hour=hour, minute=minute)
        print(f"Next daily refresh scheduled in {wait_sec:.0f}s (at {hour:02d}:{minute:02d} local).")
        if stopper.wait(timeout=wait_sec):
            break
        report = run_daily_refresh(prefer_live=prefer_live)
        runs += 1
        print(
            f"[{report.last_run_at}] Refresh status={report.status} "
            f"schemes={report.schemes_updated} chunks={report.chunks_indexed}"
        )
        if max_runs is not None and runs >= max_runs:
            break

    return 0
