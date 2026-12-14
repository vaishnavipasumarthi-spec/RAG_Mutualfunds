"""Scheme entity resolver: maps full names, partial names, and aliases to exact scheme_id."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Iterable, List, Optional
from pydantic import BaseModel

from config.settings import SchemeSourceConfig, load_sources_registry

try:
    from rapidfuzz import fuzz as _rapidfuzz
except ImportError:  # pragma: no cover - optional acceleration
    _rapidfuzz = None


_QUERY_FILLER_TOKENS = {
    "what",
    "is",
    "the",
    "of",
    "for",
    "in",
    "on",
    "to",
    "a",
    "an",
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
    "net",
    "asset",
    "value",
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
    "ter",
    "exit",
    "load",
    "minimum",
    "min",
    "sip",
    "lumpsum",
    "investment",
    "riskometer",
    "risk",
    "level",
    "benchmark",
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
    tokens = [t for t in norm.split() if t not in _QUERY_FILLER_TOKENS]
    # Normalize "multi cap" -> keep both or handle "multicap" uniformly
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
    """Deterministic + fuzzy resolver preventing cross-fund confusion."""

    def __init__(self, schemes: Optional[Iterable[SchemeSourceConfig]] = None) -> None:
        if schemes is None:
            schemes = load_sources_registry().schemes
        self._schemes: List[SchemeSourceConfig] = list(schemes)

    def resolve(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.55,
    ) -> List[SchemeMatch]:
        """Resolve a user query to matching canonical scheme_id(s)."""
        norm_query = _normalize_text(query)
        q_tokens = _core_tokens(query)
        if not norm_query or not q_tokens:
            return []

        q_core_str = " ".join(q_tokens)
        q_token_set = set(q_tokens)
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
            scheme_brands = (
                set(_core_tokens(scheme.amc_name)) | set(_core_tokens(scheme.scheme_name))
            ) & _AMC_BRAND_TOKENS
            for alias in scheme.aliases:
                scheme_brands |= set(_core_tokens(alias)) & _AMC_BRAND_TOKENS
            if scheme_brands and not (q_token_set & scheme_brands):
                continue

            best_score = 0.0
            best_via = "fuzzy"

            candidates = [scheme.scheme_name, *scheme.aliases]
            for idx, cand in enumerate(candidates):
                norm_cand = _normalize_text(cand)
                if norm_cand and norm_cand in norm_query:
                    # Reward longer, more specific alias/name matches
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

                # Penalize conflicts on distinctive category words (e.g., small vs multicap)
                q_distinct = q_token_set & _DISTINCTIVE_CONCEPT_TOKENS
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

    def resolve_best(self, query: str, min_score: float = 0.55) -> Optional[SchemeMatch]:
        """Return the highest-scoring SchemeMatch or None if no scheme matched."""
        results = self.resolve(query, top_k=1, min_score=min_score)
        return results[0] if results else None
