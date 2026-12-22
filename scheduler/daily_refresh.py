"""Daily data refresh job and scheduler for Phase 1 scraping + AMFI NAVs + Phase 2 re-indexing."""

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
from ingestion.amfi_nav import (
    AMFINavEntry,
    apply_amfi_nav_to_record,
    fetch_amfi_navs,
    parse_amfi_navall,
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
    assert_no_performance_claims,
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
    amfi_navs_updated: int = 0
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
    amfi_fetch_fn: Optional[Callable[..., Dict[str, AMFINavEntry]]] = fetch_amfi_navs,
) -> RefreshReport:
    """Refresh Phase 1 data (live AMFI NAVs + snapshots) and rebuild Phase 2 index."""
    ensure_data_dirs()
    registry = load_sources_registry()
    settings = AppSettings()

    schemes: List[SchemeFactRecord] = []
    general_faqs: List[GeneralFAQRecord] = []
    live_fetched: List[str] = []
    snapshot_fallbacks: List[str] = []
    failed: Dict[str, str] = {}

    amfi_entries: Dict[str, AMFINavEntry] = {}
    if prefer_live and amfi_fetch_fn is not None:
        try:
            amfi_entries = amfi_fetch_fn(
                registry.allowed_domains,
                settings=settings,
                raw_dir=raw_dir,
            )
            if amfi_entries:
                live_fetched.append("amfi_navall")
        except Exception:
            amfi_entries = {}

    if not amfi_entries:
        cached_amfi = raw_dir / "amfi_navall.txt"
        if cached_amfi.exists():
            mtime_date = datetime.fromtimestamp(
                cached_amfi.stat().st_mtime, tz=timezone.utc
            ).strftime("%Y-%m-%d")
            amfi_entries = parse_amfi_navall(
                cached_amfi.read_text(encoding="utf-8", errors="replace"),
                scraped_at=mtime_date,
            )

    def acquire(doc_id: str, url: str) -> Optional[FetchedDocument]:
        txt_snapshot = raw_dir / f"{doc_id}.txt"
        html_snapshot = raw_dir / f"{doc_id}.html"
        # Broad directory/SPA general pages keep their concise curated .txt snapshots
        if txt_snapshot.exists() and doc_id in {
            "elss-lock-in-rules",
            "capital-gains-statement-download",
        }:
            snapshot_fallbacks.append(doc_id)
            return load_local_snapshot(doc_id, url, registry.allowed_domains, raw_dir=raw_dir)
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

    amfi_navs_updated = 0
    for scheme_cfg in registry.schemes:
        doc = acquire(scheme_cfg.scheme_id, scheme_cfg.url)
        if doc is None:
            continue
        sanitized = sanitize_html(doc.html)
        record = parse_scheme_document(scheme_cfg, doc, sanitized)
        if scheme_cfg.amfi_scheme_code and scheme_cfg.amfi_scheme_code in amfi_entries:
            record = apply_amfi_nav_to_record(record, amfi_entries[scheme_cfg.amfi_scheme_code])
            amfi_navs_updated += 1
        schemes.append(record)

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
        amfi_navs_updated=amfi_navs_updated,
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


def verify_refreshed_data(
    processed_dir: Path = PROCESSED_DATA_DIR,
    index_db_path: Path = DEFAULT_INDEX_DB_PATH,
    expected_schemes: int = 10,
    expected_general: int = 3,
) -> List[str]:
    """Headless integrity check for refreshed Phase 1 JSONs and Phase 2 SQLite index.

    Has zero dependency on Streamlit, FastAPI, or Groq so CI/cron jobs can validate
    all mutual fund records independently of any frontend service.
    """
    errors: List[str] = []
    schemes_dir = processed_dir / "schemes"
    schemes_json = processed_dir / "schemes.json"
    general_json = processed_dir / "general_faqs.json"

    if not schemes_json.exists():
        errors.append(f"Missing {schemes_json}")
        return errors
    if not general_json.exists():
        errors.append(f"Missing {general_json}")
        return errors

    raw_schemes = json.loads(schemes_json.read_text(encoding="utf-8"))
    raw_general = json.loads(general_json.read_text(encoding="utf-8"))

    if len(raw_schemes) != expected_schemes:
        errors.append(f"Expected {expected_schemes} schemes, found {len(raw_schemes)}")
    if len(raw_general) != expected_general:
        errors.append(f"Expected {expected_general} general docs, found {len(raw_general)}")

    required_fields = (
        "scheme_id",
        "scheme_name",
        "nav",
        "aum",
        "expense_ratio",
        "exit_load",
        "min_sip",
        "riskometer",
        "benchmark",
        "fund_manager",
        "source_url",
        "scraped_at",
    )
    validated_schemes: List[SchemeFactRecord] = []
    for item in raw_schemes:
        rec = SchemeFactRecord(**item)
        validated_schemes.append(rec)
        per_file = schemes_dir / f"{rec.scheme_id}.json"
        if not per_file.exists():
            errors.append(f"Missing per-scheme JSON file: {per_file.name}")
        for field_name in required_fields:
            val = getattr(rec, field_name, None)
            if not val or not str(val).strip():
                errors.append(f"Scheme '{rec.scheme_id}' missing required field '{field_name}'")

    validated_general = [GeneralFAQRecord(**g) for g in raw_general]
    try:
        assert_no_performance_claims(validated_schemes)
        assert_no_performance_claims(validated_general)
    except ValueError as exc:
        errors.append(str(exc))

    store = ExactSchemeStore(db_path=index_db_path)
    indexed_schemes = store.list_schemes()
    if len(indexed_schemes) != expected_schemes:
        errors.append(
            f"SQLite index has {len(indexed_schemes)} schemes, expected {expected_schemes}"
        )
    indexed_chunks = store.get_chunks()
    if len(indexed_chunks) < 200:
        errors.append(f"SQLite index has only {len(indexed_chunks)} chunks (expected >= 200)")

    return errors


def load_refresh_status(status_path: Path = DEFAULT_REFRESH_STATUS_PATH) -> Optional[Dict[str, Any]]:
    """Load the latest daily refresh status JSON if present."""
    if not status_path.exists():
        return None
    try:
        return json.loads(status_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def ensure_fresh_daily_data(
    status_path: Path = DEFAULT_REFRESH_STATUS_PATH,
    prefer_live: bool = True,
) -> Optional[RefreshReport]:
    """Automatically run a daily refresh if no refresh has succeeded for today's UTC date."""
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    status = load_refresh_status(status_path)
    if (
        status
        and str(status.get("last_run_at", "")).startswith(today_utc)
        and int(status.get("amfi_navs_updated", 0)) >= 10
    ):
        return None
    try:
        return run_daily_refresh(prefer_live=prefer_live, status_path=status_path)
    except Exception:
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
            f"schemes={report.schemes_updated} amfi_navs={report.amfi_navs_updated} "
            f"chunks={report.chunks_indexed}"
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
            f"schemes={report.schemes_updated} amfi_navs={report.amfi_navs_updated} "
            f"chunks={report.chunks_indexed}"
        )
        if max_runs is not None and runs >= max_runs:
            break

    return 0
