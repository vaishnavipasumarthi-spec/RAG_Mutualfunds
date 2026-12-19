"""Scheme entity resolver: maps full names, partial names, aliases, and AMC queries to scheme_id(s)."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Iterable, List, Optional, Set
from pydantic import BaseModel

from config.settings import SchemeSourceConfig, load_sources_registry

try:
    from rapidfuzz import fuzz as _rapidfuzz
except ImportError:  # pragma: no cover - optional acceleration
    _rapidfuzz = None


_QUERY_FILLER_TOKENS = {
    "what",
    "is",
    "are",
    "was",
    "were",
    "the",
    "of",
    "for",
    "in",
    "on",
    "to",
    "a",
    "an",
    "and",
    "or",
    "both",
    "all",
    "each",
    "every",
    "current",
    "latest",
    "today",
    "tell",
    "me",
    "about",
    "who",
    "manages",
    "managed",
    "by",
    "manager",
    "managers",
    "aum",
    "assets",
    "under",
    "management",
    "size",
    "nav",
    "navs",
    "net",
    "asset",
    "value",
    "values",
    "overview",
    "objective",
    "inception",
    "date",
    "turnover",
    "holdings",
    "taxation",
    "tax",
    "please",
    "give",
    "show",
    "expense",
    "ratio",
    "ratios",
    "ter",
    "exit",
    "load",
    "loads",
    "minimum",
    "min",
    "sip",
    "lumpsum",
    "investment",
    "riskometer",
    "risk",
    "level",
    "benchmark",
    "benchmarks",
    "index",
    "lock",
    "lockin",
    "period",
    "elss",
    "how",
    "download",
    "capital",
    "gains",
    "statement",
    "fund",
    "funds",
    "scheme",
    "schemes",
    "mutual",
    "direct",
    "plan",
    "growth",
    "option",
}

_DISTINCTIVE_CONCEPT_TOKENS = {
    "small",
    "multi",
    "multicap",
    "large",
    "mid",
    "flexi",
    "contra",
    "opportunities",
    "core",
}

_AMC_BRAND_TOKENS = {
    "icici",
    "prudential",
    "pru",
    "hdfc",
    "nippon",
    "parag",
    "parikh",
    "ppfas",
    "sbi",
    "kotak",
    "bandhan",
    "axis",
}

_AMC_SECONDARY_WORDS = {"india", "mahindra", "equity"}

_COMPOUND_CATEGORY_SPLITS = {
    "smallcap": ("small", "cap"),
    "midcap": ("mid", "cap"),
    "largecap": ("large", "cap"),
    "flexicap": ("flexi", "cap"),
    "largemidcap": ("large", "mid", "cap"),
}


class SchemeMatch(BaseModel):
    """Resolved scheme candidate with confidence score and match method."""

    scheme_id: str
    scheme_name: str
    score: float
    matched_via: str


def _normalize_text(text: str) -> str:
    cleaned = text.lower().replace("&", " and ").replace("-", " ")
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return " ".join(cleaned.split())


def _core_tokens(text: str) -> List[str]:
    norm = _normalize_text(text)
    expanded: List[str] = []
    for tok in norm.split():
        if tok in _COMPOUND_CATEGORY_SPLITS:
            expanded.extend(_COMPOUND_CATEGORY_SPLITS[tok])
        else:
            expanded.append(tok)

    tokens = [t for t in expanded if t not in _QUERY_FILLER_TOKENS]
    merged: List[str] = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and tokens[i] == "multi" and tokens[i + 1] == "cap":
            merged.append("multicap")
            i += 2
            continue
        merged.append(tokens[i])
        i += 1
    return merged


def _fuzzy_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if _rapidfuzz is not None:
        return float(_rapidfuzz.token_set_ratio(a, b)) / 100.0
    return SequenceMatcher(None, a, b).ratio()


class SchemeEntityResolver:
    """Deterministic + fuzzy resolver supporting single-scheme and multi-scheme AMC queries."""

    def __init__(self, schemes: Optional[Iterable[SchemeSourceConfig]] = None) -> None:
        if schemes is None:
            schemes = load_sources_registry().schemes
        self._schemes: List[SchemeSourceConfig] = list(schemes)

    @staticmethod
    def _scheme_brand_tokens(scheme: SchemeSourceConfig) -> Set[str]:
        brands = (
            set(_core_tokens(scheme.amc_name)) | set(_core_tokens(scheme.scheme_name))
        ) & _AMC_BRAND_TOKENS
        for alias in scheme.aliases:
            brands |= set(_core_tokens(alias)) & _AMC_BRAND_TOKENS
        return brands

    @staticmethod
    def _scheme_distinctive_tokens(scheme: SchemeSourceConfig) -> Set[str]:
        distinct = set(_core_tokens(scheme.scheme_name)) & _DISTINCTIVE_CONCEPT_TOKENS
        for alias in scheme.aliases:
            distinct |= set(_core_tokens(alias)) & _DISTINCTIVE_CONCEPT_TOKENS
        return distinct

    def resolve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.55,
    ) -> List[SchemeMatch]:
        """Resolve a user query to matching canonical scheme_id(s)."""
        norm_query = _normalize_text(query)
        q_tokens = _core_tokens(query)
        if not norm_query or not q_tokens:
            return []

        q_core_str = " ".join(q_tokens)
        q_token_set = set(q_tokens)
        q_brands = q_token_set & _AMC_BRAND_TOKENS
        q_distinct = q_token_set & _DISTINCTIVE_CONCEPT_TOKENS
        non_brand_tokens = q_token_set - _AMC_BRAND_TOKENS - _AMC_SECONDARY_WORDS
        is_amc_only_query = bool(q_brands) and not non_brand_tokens

        matches: List[SchemeMatch] = []

        for scheme in self._schemes:
            if scheme.scheme_id in query.lower():
                matches.append(
                    SchemeMatch(
                        scheme_id=scheme.scheme_id,
                        scheme_name=scheme.scheme_name,
                        score=1.0,
                        matched_via="exact_id",
                    )
                )
                continue

            # Require at least one AMC/brand token of this scheme so unrelated AMCs
            # (e.g., "Mirae Asset Large Cap") never falsely match an indexed scheme.
            scheme_brands = self._scheme_brand_tokens(scheme)
            if scheme_brands and not (q_token_set & scheme_brands):
                continue

            # AMC-only query (e.g., "nav of Axis fund", "expense ratio of Nippon mutual fund"):
            # match every indexed scheme belonging to that AMC with equal confidence.
            if is_amc_only_query and (q_brands & scheme_brands):
                matches.append(
                    SchemeMatch(
                        scheme_id=scheme.scheme_id,
                        scheme_name=scheme.scheme_name,
                        score=0.88,
                        matched_via="amc_brand",
                    )
                )
                continue

            # Scheme-level category guard: if the user specified category keywords
            # (e.g., "Multicap" or "Small Cap"), exclude sibling schemes of the same AMC
            # whose entire scheme/alias set lacks all of those category keywords.
            scheme_distinct = self._scheme_distinctive_tokens(scheme)
            if q_distinct and scheme_distinct and not (q_distinct & scheme_distinct):
                continue

            best_score = 0.0
            best_via = "fuzzy"

            candidates = [scheme.scheme_name, *scheme.aliases]
            for idx, cand in enumerate(candidates):
                norm_cand = _normalize_text(cand)
                if norm_cand and norm_cand in norm_query:
                    specificity = min(0.08, len(norm_cand.split()) * 0.015)
                    score = 0.91 + specificity
                    if score > best_score:
                        best_score = score
                        best_via = "alias" if idx > 0 else "exact_name"
                    continue

                cand_tokens = _core_tokens(cand)
                if not cand_tokens:
                    continue
                cand_set = set(cand_tokens)
                overlap = q_token_set & cand_set
                if not overlap:
                    continue

                c_distinct = cand_set & _DISTINCTIVE_CONCEPT_TOKENS
                if q_distinct and c_distinct and not (q_distinct & c_distinct):
                    continue

                recall_q = len(overlap) / len(q_token_set)
                recall_c = len(overlap) / len(cand_set)
                fuzz_score = _fuzzy_similarity(q_core_str, " ".join(cand_tokens))
                combined = 0.45 * recall_q + 0.35 * recall_c + 0.20 * fuzz_score

                if combined > best_score:
                    best_score = combined
                    best_via = "alias_fuzzy" if idx > 0 else "fuzzy"

            if best_score >= min_score:
                matches.append(
                    SchemeMatch(
                        scheme_id=scheme.scheme_id,
                        scheme_name=scheme.scheme_name,
                        score=round(min(best_score, 1.0), 4),
                        matched_via=best_via,
                    )
                )

        matches.sort(key=lambda m: m.score, reverse=True)
        return matches[:top_k]

    def resolve_active(
        self,
        query: str,
        min_score: float = 0.55,
        multi_gap: float = 0.10,
    ) -> List[SchemeMatch]:
        """Return all equally/strongly matched schemes (e.g., both Axis funds on 'Axis fund')."""
        matches = self.resolve(query, top_k=5, min_score=min_score)
        if not matches:
            return []
        top = matches[0]
        if len(matches) == 1:
            return [top]

        active = [top]
        for candidate in matches[1:]:
            if candidate.score >= 0.75 and (top.score - candidate.score) <= multi_gap:
                active.append(candidate)
        return active

    def resolve_best(self, query: str, min_score: float = 0.55) -> Optional[SchemeMatch]:
        """Return the highest-scoring SchemeMatch or None if no scheme matched."""
        results = self.resolve(query, top_k=1, min_score=min_score)
        return results[0] if results else None
