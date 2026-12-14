"""Output verifier enforcing <=3 sentences, single allowlisted source link, and timestamp."""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Iterable, List, Optional
from urllib.parse import urlparse
from pydantic import BaseModel

from config.settings import load_sources_registry


DEFAULT_EDUCATIONAL_URL = "https://investor.sebi.gov.in/"

_URL_RE = re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE)
_ABBR_DOT_RE = re.compile(r"\b(?:Rs|INR|No|vs|e\.g|i\.e)\.", re.IGNORECASE)
_DECIMAL_DOT_RE = re.compile(r"(\d)\.(\d)")
_LIST_NUM_DOT_RE = re.compile(r"(?:^|\s)(\d{1,2})\.(?=\s)")

_FORBIDDEN_OUTPUT_RE = re.compile(
    r"(\byou\s+should\s+(?:buy|sell|invest)\b|\bi\s+recommend\b|"
    r"\bcagr\b|\bxirr\b|\boutperformed\b|\bunderperformed\b|"
    r"\b\d+\s*(?:y|yr|year|years)\s*return\b)",
    re.IGNORECASE,
)


class VerifiedResponse(BaseModel):
    """Final compliance-verified answer payload."""

    answer: str
    source_url: str
    last_updated: str
    formatted_text: str
    sentence_count: int


def split_sentences(text: str) -> List[str]:
    """Split prose into sentences while protecting decimal numbers and 'Rs.' abbreviations."""
    normalized = " ".join(text.split())
    if not normalized:
        return []

    sentinel_dec = "<DEC_DOT>"
    sentinel_abbr = "<ABBR_DOT>"
    sentinel_list = "<LIST_DOT>"
    protected = _DECIMAL_DOT_RE.sub(rf"\1{sentinel_dec}\2", normalized)
    protected = _ABBR_DOT_RE.sub(lambda m: m.group(0)[:-1] + sentinel_abbr, protected)
    protected = _LIST_NUM_DOT_RE.sub(lambda m: m.group(0)[:-1] + sentinel_list, protected)

    parts = re.split(r"(?<=[.!?])\s+", protected)
    restored = [
        p.replace(sentinel_dec, ".")
        .replace(sentinel_abbr, ".")
        .replace(sentinel_list, ".")
        .strip()
        for p in parts
        if p.strip()
    ]
    return restored


def enforce_max_sentences(text: str, max_sentences: int = 3) -> tuple[str, int]:
    """Strip inline URLs and truncate to at most `max_sentences` sentences."""
    cleaned = _URL_RE.sub("", text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    sentences = split_sentences(cleaned)
    if not sentences:
        return "Information is unavailable in the verified sources.", 1
    capped = sentences[:max_sentences]
    joined = " ".join(capped)
    if joined[-1] not in ".!?":
        joined += "."
    return joined, len(capped)


def validate_single_source_url(
    candidate_url: Optional[str],
    allowed_domains: Optional[Iterable[str]] = None,
) -> str:
    """Validate that the citation URL belongs to the public domain allowlist."""
    domains = (
        {d.lower() for d in allowed_domains}
        if allowed_domains is not None
        else {d.lower() for d in load_sources_registry().allowed_domains}
    )
    if candidate_url:
        parsed = urlparse(candidate_url.strip())
        host = parsed.netloc.lower().split(":")[0]
        if parsed.scheme in {"https", "http"} and host in domains:
            return candidate_url.strip()
    return DEFAULT_EDUCATIONAL_URL


def verify_and_format(
    draft_text: str,
    source_url: Optional[str],
    last_updated: Optional[str] = None,
    allowed_domains: Optional[Iterable[str]] = None,
    fallback_safe_text: Optional[str] = None,
) -> VerifiedResponse:
    """Verify draft text against compliance rules and format with 1 link + freshness footer."""
    text_to_format = draft_text
    if _FORBIDDEN_OUTPUT_RE.search(text_to_format):
        text_to_format = (
            fallback_safe_text
            or "I can only share verified scheme facts and cannot provide investment advice or return comparisons."
        )

    answer, sentence_count = enforce_max_sentences(text_to_format, max_sentences=3)
    verified_url = validate_single_source_url(source_url, allowed_domains=allowed_domains)
    freshness = last_updated or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    formatted = (
        f"{answer}\n\n"
        f"Source: {verified_url}\n"
        f"Last updated from sources: {freshness}"
    )

    return VerifiedResponse(
        answer=answer,
        source_url=verified_url,
        last_updated=freshness,
        formatted_text=formatted,
        sentence_count=sentence_count,
    )
