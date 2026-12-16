"""Fact-preserving chunk builder for Phase 2 hybrid indexing."""

from __future__ import annotations

from typing import List, Optional, Tuple
from pydantic import BaseModel

from ingestion.parser import GeneralFAQRecord, SchemeFactRecord


ATTRIBUTE_TEMPLATES: Tuple[Tuple[str, str], ...] = (
    ("aum", "Assets Under Management (AUM) of {scheme_name}: {value}."),
    ("nav", "Latest Net Asset Value (NAV) of {scheme_name}: {value}."),
    ("inception_date", "Inception date of {scheme_name}: {value}."),
    ("turnover", "Portfolio turnover ratio of {scheme_name}: {value}."),
    ("fund_manager", "Fund manager(s) of {scheme_name}: {value}."),
    ("about_fund", "About {scheme_name}: {value}"),
    ("investment_objective", "Investment objective of {scheme_name}: {value}"),
    ("holdings", "Holdings and sector allocation of {scheme_name}: {value}"),
    ("taxation", "Taxation rules for {scheme_name}: {value}"),
    ("expense_ratio", "Expense ratio of {scheme_name}: {value}."),
    ("exit_load", "Exit load for {scheme_name}: {value}."),
    ("min_sip", "Minimum SIP investment for {scheme_name}: {value}."),
    ("min_lumpsum", "Minimum lumpsum investment for {scheme_name}: {value}."),
    ("lock_in_period", "Lock-in period for {scheme_name}: {value}."),
    ("riskometer", "Riskometer rating of {scheme_name}: {value}."),
    ("benchmark", "Benchmark index of {scheme_name}: {value}."),
    ("category", "Fund category of {scheme_name}: {value}."),
)


class FactChunk(BaseModel):
    """Atomic or summary text chunk with strict single-source provenance."""

    chunk_id: str
    doc_id: str
    scheme_id: Optional[str] = None
    scheme_name: Optional[str] = None
    topic: str
    source_type: str
    text: str
    source_url: str
    scraped_at: str


def build_scheme_chunks(record: SchemeFactRecord) -> List[FactChunk]:
    """Generate a canonical summary chunk, atomic attribute chunks, and FAQ chunks."""
    chunks: List[FactChunk] = []

    summary_parts = [
        f"Scheme: {record.scheme_name} ({record.plan_type})",
        f"AMC: {record.amc_name}",
    ]
    for field_name, template in ATTRIBUTE_TEMPLATES:
        val = getattr(record, field_name, None)
        if val:
            label = field_name.replace("_", " ").title()
            summary_parts.append(f"{label}: {val}")
            chunks.append(
                FactChunk(
                    chunk_id=f"{record.scheme_id}::{field_name}",
                    doc_id=record.scheme_id,
                    scheme_id=record.scheme_id,
                    scheme_name=record.scheme_name,
                    topic=field_name,
                    source_type="scheme",
                    text=template.format(scheme_name=record.scheme_name, value=val),
                    source_url=record.source_url,
                    scraped_at=record.scraped_at,
                )
            )

    chunks.insert(
        0,
        FactChunk(
            chunk_id=f"{record.scheme_id}::summary",
            doc_id=record.scheme_id,
            scheme_id=record.scheme_id,
            scheme_name=record.scheme_name,
            topic="summary",
            source_type="scheme",
            text=" | ".join(summary_parts),
            source_url=record.source_url,
            scraped_at=record.scraped_at,
        ),
    )

    for idx, faq in enumerate(record.faqs):
        q = faq.get("question", "").strip()
        a = faq.get("answer", "").strip()
        if not q or not a:
            continue
        chunks.append(
            FactChunk(
                chunk_id=f"{record.scheme_id}::faq_{idx}",
                doc_id=record.scheme_id,
                scheme_id=record.scheme_id,
                scheme_name=record.scheme_name,
                topic="faq",
                source_type="scheme",
                text=f"{record.scheme_name} FAQ - Q: {q} A: {a}",
                source_url=record.source_url,
                scraped_at=record.scraped_at,
            )
        )

    return chunks


def _split_text_windows(text: str, max_chars: int = 800, overlap: int = 120) -> List[str]:
    """Split long procedural text into overlapping windows along line/word boundaries."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    windows: List[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + max_chars)
        if end < len(cleaned):
            space_idx = cleaned.rfind(" ", start, end)
            if space_idx > start + max_chars // 2:
                end = space_idx
        windows.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        next_start = max(start + 1, end - overlap)
        space_after = cleaned.find(" ", next_start)
        start = space_after + 1 if space_after != -1 and space_after < end else next_start
    return windows


def build_general_chunks(record: GeneralFAQRecord) -> List[FactChunk]:
    """Generate procedural and educational chunks from general official public pages."""
    chunks: List[FactChunk] = []

    for idx, window in enumerate(_split_text_windows(record.summary_text)):
        chunks.append(
            FactChunk(
                chunk_id=f"{record.doc_id}::body_{idx}",
                doc_id=record.doc_id,
                scheme_id=None,
                scheme_name=None,
                topic=record.topic,
                source_type="general",
                text=f"{record.title}: {window}",
                source_url=record.source_url,
                scraped_at=record.scraped_at,
            )
        )

    for idx, faq in enumerate(record.faq_pairs):
        q = faq.get("question", "").strip()
        a = faq.get("answer", "").strip()
        if not q or not a:
            continue
        chunks.append(
            FactChunk(
                chunk_id=f"{record.doc_id}::faq_{idx}",
                doc_id=record.doc_id,
                scheme_id=None,
                scheme_name=None,
                topic=record.topic,
                source_type="general",
                text=f"{record.title} - Q: {q} A: {a}",
                source_url=record.source_url,
                scraped_at=record.scraped_at,
            )
        )

    return chunks


def build_all_chunks(
    schemes: List[SchemeFactRecord],
    general_faqs: List[GeneralFAQRecord],
) -> List[FactChunk]:
    """Build all scheme and general chunks from Phase 1 records."""
    all_chunks: List[FactChunk] = []
    for scheme in schemes:
        all_chunks.extend(build_scheme_chunks(scheme))
    for general in general_faqs:
        all_chunks.extend(build_general_chunks(general))
    return all_chunks
