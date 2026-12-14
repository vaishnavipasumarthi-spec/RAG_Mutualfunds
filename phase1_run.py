"""Phase 1 CLI runner: Fetch, sanitize, parse, and validate mutual fund facts."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys
import time
from typing import List, Tuple

from config.settings import AppSettings, ensure_data_dirs, load_sources_registry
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


@dataclass(frozen=True)
class IngestionError:
    """Records a failed or blocked source URL without halting other sources."""

    doc_id: str
    url: str
    reason: str


def run_phase1(from_local: bool = False, include_general: bool = True) -> int:
    """Execute Phase 1 ingestion pipeline and return exit code (0 on full success)."""
    ensure_data_dirs()
    registry = load_sources_registry()
    settings = AppSettings()

    schemes: List[SchemeFactRecord] = []
    general_faqs: List[GeneralFAQRecord] = []
    errors: List[IngestionError] = []

    def acquire(doc_id: str, url: str) -> FetchedDocument | None:
        try:
            if from_local:
                doc = load_local_snapshot(doc_id, url, registry.allowed_domains)
                if doc is None:
                    errors.append(
                        IngestionError(
                            doc_id=doc_id,
                            url=url,
                            reason=f"Missing local snapshot data/raw/{doc_id}.html",
                        )
                    )
                return doc

            doc = fetch_url(doc_id, url, registry.allowed_domains, settings=settings)
            time.sleep(settings.request_delay_seconds)
            return doc
        except AntiBotChallengeError as exc:
            errors.append(IngestionError(doc_id=doc_id, url=url, reason=str(exc)))
        except Exception as exc:
            errors.append(IngestionError(doc_id=doc_id, url=url, reason=str(exc)))
        return None

    for scheme_cfg in registry.schemes:
        fetched = acquire(scheme_cfg.scheme_id, scheme_cfg.url)
        if not fetched:
            continue
        sanitized = sanitize_html(fetched.html)
        schemes.append(parse_scheme_document(scheme_cfg, fetched, sanitized))

    if include_general:
        for gen_cfg in registry.general_sources:
            fetched = acquire(gen_cfg.doc_id, gen_cfg.url)
            if not fetched:
                continue
            sanitized = sanitize_html(fetched.html)
            general_faqs.append(parse_general_document(gen_cfg, fetched, sanitized))

    schemes_path, general_path, schemes_dir = write_processed_outputs(schemes, general_faqs)

    print("=== Phase 1 Ingestion Summary ===")
    print(f"Schemes parsed      : {len(schemes)} / {len(registry.schemes)}")
    print(f"General docs parsed : {len(general_faqs)} / {len(registry.general_sources) if include_general else 0}")
    print(f"Per-scheme JSON dir : {schemes_dir}")
    print(f"Schemes output      : {schemes_path}")
    print(f"General output      : {general_path}")

    if errors:
        print(f"\nBlocked / Failed sources ({len(errors)}):")
        for err in errors:
            print(f"  - [{err.doc_id}] {err.reason}")
        return 1

    return 0


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 1 mutual fund facts ingestion (allowlisted public URLs only)."
    )
    parser.add_argument(
        "--from-local",
        action="store_true",
        help="Read pre-saved HTML snapshots from data/raw/<id>.html instead of fetching live.",
    )
    parser.add_argument(
        "--schemes-only",
        action="store_true",
        help="Only ingest the 10 mutual fund scheme pages.",
    )
    args = parser.parse_args(argv)
    return run_phase1(from_local=args.from_local, include_general=not args.schemes_only)


if __name__ == "__main__":
    sys.exit(main())
