"""Canonical schema extraction and Pydantic validation for Phase 1."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional

from pydantic import BaseModel, Field

from config.settings import (
    GeneralSourceConfig,
    PROCESSED_DATA_DIR,
    SchemeSourceConfig,
)
from ingestion.fetcher import FetchedDocument
from ingestion.sanitizer import PERFORMANCE_LINE_PATTERN, SanitizedContent


FIELD_KEY_ALIASES: Dict[str, tuple[str, ...]] = {
    "aum": ("aum", "fund size", "assets under management", "corpus", "fund_size"),
    "nav": ("nav", "net asset value", "latest nav", "current nav", "nav_value"),
    "fund_manager": (
        "fund_manager",
        "fund_managers",
        "fund manager",
        "fund managers",
        "managed by",
        "manager_name",
    ),
    "about_fund": (
        "about_fund",
        "about the fund",
        "about fund",
        "investment objective",
        "fund objective",
        "scheme objective",
        "investment_objective",
    ),
    "investment_objective": ("investment_objective", "investment objective", "scheme objective"),
    "inception_date": ("inception_date", "inception date", "launch date"),
    "turnover": ("turnover", "turnover ratio", "portfolio turnover"),
    "holdings": ("holdings", "top holdings"),
    "taxation": ("taxation", "tax treatment"),
    "expense_ratio": ("expense_ratio", "expense ratio", "ter"),
    "exit_load": ("exit_load", "exit load"),
    "min_sip": ("min_sip", "min sip", "minimum sip", "min. sip", "sip_min_investment"),
    "min_lumpsum": (
        "min_lumpsum",
        "min lumpsum",
        "minimum lumpsum",
        "min investment",
        "min_investment",
        "lumpsum_min_investment",
    ),
    "lock_in_period": ("lock_in_period", "lock in", "lock-in", "lock_in", "lockin_period"),
    "riskometer": ("riskometer", "risk level", "risk", "risk_grade"),
    "benchmark": ("benchmark", "benchmark index", "benchmark_name"),
    "category": ("category", "fund category", "sub_category"),
}


class SchemeFactRecord(BaseModel):
    """Canonical facts-only record for a mutual fund scheme."""

    scheme_id: str
    scheme_name: str
    amc_name: str
    aliases: List[str] = Field(default_factory=list)
    plan_type: str = "Direct - Growth"
    category: Optional[str] = None
    aum: Optional[str] = None
    nav: Optional[str] = None
    inception_date: Optional[str] = None
    turnover: Optional[str] = None
    fund_manager: Optional[str] = None
    about_fund: Optional[str] = None
    investment_objective: Optional[str] = None
    holdings: Optional[str] = None
    taxation: Optional[str] = None
    expense_ratio: Optional[str] = None
    exit_load: Optional[str] = None
    min_sip: Optional[str] = None
    min_lumpsum: Optional[str] = None
    lock_in_period: str = "Nil (Open-ended non-ELSS scheme)"
    riskometer: Optional[str] = None
    benchmark: Optional[str] = None
    faqs: List[Dict[str, str]] = Field(default_factory=list)
    source_url: str
    scraped_at: str
    content_sha256: str


class GeneralFAQRecord(BaseModel):
    """Canonical procedural or educational FAQ record from official public sources."""

    doc_id: str
    topic: str
    title: str
    summary_text: str
    faq_pairs: List[Dict[str, str]] = Field(default_factory=list)
    source_url: str
    scraped_at: str
    content_sha256: str


def _flatten_json_scalars(obj: Any, prefix: str = "") -> Dict[str, str]:
    """Flatten nested JSON dicts into normalized key->string pairs for attribute lookup."""
    flat: Dict[str, str] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}".lower() if prefix else str(k).lower()
            if isinstance(v, list):
                joined_names: List[str] = []
                for item in v:
                    if isinstance(item, dict) and "name" in item and item["name"]:
                        joined_names.append(str(item["name"]).strip())
                    elif isinstance(item, str) and item.strip():
                        joined_names.append(item.strip())
                if joined_names:
                    flat[key] = ", ".join(joined_names)
                flat.update(_flatten_json_scalars(v, key))
            elif isinstance(v, dict):
                flat.update(_flatten_json_scalars(v, key))
            elif v is not None and str(v).strip():
                flat[key] = str(v).strip()
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            flat.update(_flatten_json_scalars(item, f"{prefix}[{idx}]"))
    return flat


def _lookup_from_mappings(
    aliases: tuple[str, ...],
    key_values: Dict[str, str],
    flat_json: Dict[str, str],
) -> Optional[str]:
    """Find the first matching non-empty value in HTML tables, cards, or Next.js JSON."""
    normalized_kvs = {k.strip().lower(): v.strip() for k, v in key_values.items()}
    for alias in aliases:
        if alias in normalized_kvs and normalized_kvs[alias]:
            return normalized_kvs[alias]
    for alias in aliases:
        for k, v in normalized_kvs.items():
            if alias in k and v:
                return v

    for alias in aliases:
        alias_norm = alias.replace(" ", "_")
        for k, v in flat_json.items():
            leaf = k.split(".")[-1]
            if (alias == leaf or alias_norm == leaf or alias in leaf or alias_norm in leaf) and v:
                return v
    return None


def _lookup_from_clean_text(aliases: tuple[str, ...], clean_text: str) -> Optional[str]:
    """Fallback single-line regex extraction from sanitized text."""
    lines = [line.strip() for line in clean_text.splitlines() if line.strip()]
    for idx, line in enumerate(lines):
        lower_line = line.lower()
        for alias in aliases:
            pattern = re.compile(rf"^{re.escape(alias)}\s*[:\-]\s*(.+)$", re.IGNORECASE)
            match = pattern.match(line)
            if match:
                return match.group(1).strip()
            if lower_line == alias and idx + 1 < len(lines):
                return lines[idx + 1]
    return None


def _sanitize_about_text(text: Optional[str]) -> Optional[str]:
    """Ensure descriptive text is concise and free of performance/return sentences."""
    if not text:
        return None
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    safe = [s for s in sentences if not PERFORMANCE_LINE_PATTERN.search(s)]
    cleaned = " ".join(safe).strip()
    return cleaned[:1500] if cleaned else None


def _split_min_lumpsum_sip(key_values: Dict[str, str]) -> tuple[Optional[str], Optional[str]]:
    """Split combined 'Min Lumpsum/SIP' values such as '₹100/₹100'."""
    combined = key_values.get("min_lumpsum_sip")
    if not combined or "/" not in combined:
        return None, None
    parts = [p.strip() for p in combined.split("/", 1)]
    return (parts[0] or None), (parts[1] or None)


def _enrich_from_faqs(
    extracted: Dict[str, Optional[str]],
    faqs: List[Dict[str, str]],
) -> None:
    """Use factual FAQ answers to enrich terse overview values (e.g., exit load duration)."""
    for faq in faqs:
        q = faq.get("question", "").lower()
        a = faq.get("answer", "").strip()
        if not a:
            continue
        if "exit load" in q:
            # Prefer full exit load sentence if overview only had percentage like '1.0%'
            first_sentence = re.split(r"(?<=[.!?])\s+", a)[0].strip()
            if first_sentence and (
                not extracted.get("exit_load")
                or len(first_sentence) > len(extracted["exit_load"] or "")
            ):
                extracted["exit_load"] = first_sentence
        elif "fund manager" in q and not extracted.get("fund_manager"):
            m = re.search(r"fund managers?\s+(?:are|is)\s+([^.]+)", a, re.IGNORECASE)
            if m:
                extracted["fund_manager"] = m.group(1).strip()


def parse_scheme_document(
    config: SchemeSourceConfig,
    fetched: FetchedDocument,
    sanitized: SanitizedContent,
) -> SchemeFactRecord:
    """Build and validate a SchemeFactRecord from fetched and sanitized content."""
    flat_json = _flatten_json_scalars(sanitized.next_data)
    extracted: Dict[str, Optional[str]] = {}

    for field_name, aliases in FIELD_KEY_ALIASES.items():
        value = _lookup_from_mappings(aliases, sanitized.key_values, flat_json)
        if not value and field_name not in {"about_fund", "investment_objective", "holdings", "taxation"}:
            value = _lookup_from_clean_text(aliases, sanitized.clean_text)
        extracted[field_name] = value

    # Handle combined 'Min Lumpsum/SIP' (e.g., '₹100/₹100')
    combo_lumpsum, combo_sip = _split_min_lumpsum_sip(sanitized.key_values)
    if not extracted.get("min_lumpsum") and combo_lumpsum:
        extracted["min_lumpsum"] = combo_lumpsum
    if not extracted.get("min_sip") and combo_sip:
        extracted["min_sip"] = combo_sip

    _enrich_from_faqs(extracted, sanitized.faq_pairs)

    about_fund = _sanitize_about_text(sanitized.about_fund or extracted.get("about_fund"))
    lock_in = extracted.get("lock_in_period") or (
        "3 years" if "elss" in config.scheme_name.lower() else "Nil (Open-ended non-ELSS scheme)"
    )

    return SchemeFactRecord(
        scheme_id=config.scheme_id,
        scheme_name=config.scheme_name,
        amc_name=config.amc_name,
        aliases=config.aliases,
        category=extracted.get("category"),
        aum=extracted.get("aum"),
        nav=extracted.get("nav"),
        inception_date=extracted.get("inception_date"),
        turnover=extracted.get("turnover"),
        fund_manager=extracted.get("fund_manager"),
        about_fund=about_fund,
        investment_objective=_sanitize_about_text(extracted.get("investment_objective")),
        holdings=_sanitize_about_text(extracted.get("holdings")),
        taxation=_sanitize_about_text(extracted.get("taxation")),
        expense_ratio=extracted.get("expense_ratio"),
        exit_load=extracted.get("exit_load"),
        min_sip=extracted.get("min_sip"),
        min_lumpsum=extracted.get("min_lumpsum"),
        lock_in_period=lock_in,
        riskometer=extracted.get("riskometer"),
        benchmark=extracted.get("benchmark"),
        faqs=sanitized.faq_pairs,
        source_url=fetched.url,
        scraped_at=fetched.scraped_at,
        content_sha256=fetched.sha256,
    )


def parse_general_document(
    config: GeneralSourceConfig,
    fetched: FetchedDocument,
    sanitized: SanitizedContent,
) -> GeneralFAQRecord:
    """Build and validate a GeneralFAQRecord for procedural/educational pages."""
    return GeneralFAQRecord(
        doc_id=config.doc_id,
        topic=config.topic,
        title=config.title,
        summary_text=sanitized.clean_text[:20000],
        faq_pairs=sanitized.faq_pairs,
        source_url=fetched.url,
        scraped_at=fetched.scraped_at,
        content_sha256=fetched.sha256,
    )


def assert_no_performance_claims(records: Iterable[BaseModel]) -> None:
    """Verify no historical return or CAGR strings leaked into processed outputs."""
    for record in records:
        serialized = record.model_dump_json()
        if PERFORMANCE_LINE_PATTERN.search(serialized):
            raise ValueError(
                f"Performance/return claim detected in processed record: {serialized[:200]}"
            )


def write_processed_outputs(
    schemes: List[SchemeFactRecord],
    general_faqs: List[GeneralFAQRecord],
    output_dir: Path = PROCESSED_DATA_DIR,
) -> tuple[Path, Path, Path]:
    """Write combined JSON files plus one separate JSON file per mutual fund."""
    output_dir.mkdir(parents=True, exist_ok=True)
    schemes_dir = output_dir / "schemes"
    schemes_dir.mkdir(parents=True, exist_ok=True)

    assert_no_performance_claims(schemes)
    assert_no_performance_claims(general_faqs)

    for scheme in schemes:
        per_scheme_path = schemes_dir / f"{scheme.scheme_id}.json"
        per_scheme_path.write_text(
            json.dumps(scheme.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    schemes_path = output_dir / "schemes.json"
    general_path = output_dir / "general_faqs.json"

    schemes_path.write_text(
        json.dumps([s.model_dump() for s in schemes], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    general_path.write_text(
        json.dumps([g.model_dump() for g in general_faqs], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return schemes_path, general_path, schemes_dir
