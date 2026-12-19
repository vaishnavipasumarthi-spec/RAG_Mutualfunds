"""Intent and policy router enforcing facts-only, no-advice, no-performance rules."""

from __future__ import annotations

from enum import Enum
import re
from typing import List, Optional
from pydantic import BaseModel, Field

from phase2.resolver import SchemeEntityResolver, SchemeMatch


class QueryIntent(str, Enum):
    """Supported policy routing categories."""

    FACTUAL_SCHEME = "FACTUAL_SCHEME"
    PROCEDURAL_FAQ = "PROCEDURAL_FAQ"
    ADVISORY_OPINION = "ADVISORY_OPINION"
    PERFORMANCE_CLAIM = "PERFORMANCE_CLAIM"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class RouteDecision(BaseModel):
    """Outcome of classifying a clean user query."""

    intent: QueryIntent
    matched_scheme: Optional[SchemeMatch] = None
    matched_schemes: List[SchemeMatch] = Field(default_factory=list)
    reason: str


_ADVISORY_RE = re.compile(
    r"(\bshould\s+i\s+(?:buy|sell|hold|invest|exit|redeem|switch|start|stop)\b|"
    r"\b(?:can|could)\s+i\s+(?:buy|invest\s+in)\b|"
    r"\b(?:is\s+it|is\s+this)\s+(?:good|bad|safe|worth|right)\s+(?:to\s+buy|to\s+invest|for\s+me)\b|"
    r"\bwhich\b.*\b(?:funds?|mutual\s+funds?|schemes?)\b.*\b(?:is\s+best|are\s+best|should\s+i\s+(?:buy|choose|pick|invest))\b|"
    r"\brecommend(?:ation)?\b|\badvis[eo]\b|\bsuggest\s+(?:a|me|which)\s+fund\b|"
    r"\bportfolio\s+allocation\b|\bwhere\s+should\s+i\s+invest\b)",
    re.IGNORECASE,
)

_PERFORMANCE_RE = re.compile(
    r"(\b\d+\s*(?:y|yr|yrs|year|years|m|mo|month|months)\s*(?:return|returns|cagr|xirr)\b|"
    r"\b(?:cagr|xirr|alpha|sharpe|sortino|trailing\s+returns?|rolling\s+returns?|"
    r"historical\s+returns?|annuali[sz]ed\s+returns?|past\s+returns?|returns?\s+of|"
    r"what\s+(?:is|are|was|were)\s+the\s+returns?)\b|"
    r"\bcompare\s+(?:returns?|performance|funds?)\b|"
    r"\b(?:which|who)\s+(?:performed|gave\s+(?:higher|better|more)\s+returns?|outperformed)\b|"
    r"\bcompute\s+returns?\b|\bcalculate\s+returns?\b)",
    re.IGNORECASE,
)

_PROCEDURAL_RE = re.compile(
    r"(\bcapital[\s-]*gains?\b|\bcas\b|\bdownload\b.*\bstatement\b|"
    r"\bstatement\b.*\bdownload\b|\btax\s+statement\b|\belss\b)",
    re.IGNORECASE,
)

_FACTUAL_TOPIC_RE = re.compile(
    r"(\bexpense\s*ratio\b|\bter\b|\bexit\s*load\b|\bmin(?:imum)?\s*sip\b|"
    r"\bmin(?:imum)?\s*lump\s*sum\b|\block[\s-]*in\b|\briskometer\b|\brisk\s*(?:level|grade)\b|"
    r"\bbenchmark\b|\baum\b|\bfund\s*size\b|\bnav\b|\bnet\s+asset\s+value\b|"
    r"\bfund\s*manager\b|\bwho\s+manages\b|\binception\s*date\b|\bturnover\b|"
    r"\bholdings\b|\btaxation\b|\bstcg\b|\bltcg\b|\babout\b|\binvestment\s+objective\b)",
    re.IGNORECASE,
)


class PolicyRouter:
    """Deterministic policy-first router with scheme entity resolution."""

    def __init__(self, resolver: Optional[SchemeEntityResolver] = None) -> None:
        self.resolver = resolver or SchemeEntityResolver()

    def route(self, query: str) -> RouteDecision:
        """Classify query intent while strictly blocking advisory and performance requests."""
        cleaned = query.strip()
        if not cleaned:
            return RouteDecision(
                intent=QueryIntent.OUT_OF_SCOPE,
                reason="Empty query.",
            )

        active_matches = self.resolver.resolve_active(cleaned)
        matched_scheme = active_matches[0] if active_matches else None

        # 1. Advisory / opinionated portfolio questions are always refused
        if _ADVISORY_RE.search(cleaned):
            return RouteDecision(
                intent=QueryIntent.ADVISORY_OPINION,
                matched_scheme=matched_scheme,
                matched_schemes=active_matches,
                reason="Advisory or buy/sell recommendation requested.",
            )

        # 2. Return calculations / performance comparisons are always refused
        if _PERFORMANCE_RE.search(cleaned):
            return RouteDecision(
                intent=QueryIntent.PERFORMANCE_CLAIM,
                matched_scheme=matched_scheme,
                matched_schemes=active_matches,
                reason="Historical return calculation or performance comparison requested.",
            )

        # 3. Resolved to one or more of the 10 indexed mutual fund schemes
        if active_matches:
            ids_str = ", ".join(m.scheme_id for m in active_matches)
            return RouteDecision(
                intent=QueryIntent.FACTUAL_SCHEME,
                matched_scheme=matched_scheme,
                matched_schemes=active_matches,
                reason=f"Resolved scheme(s): {ids_str}.",
            )

        # 4. General procedural / ELSS / statement download queries
        if _PROCEDURAL_RE.search(cleaned):
            return RouteDecision(
                intent=QueryIntent.PROCEDURAL_FAQ,
                matched_scheme=None,
                reason="General procedural or ELSS regulatory FAQ.",
            )

        # 5. Factual MF concept query without an indexed scheme
        if _FACTUAL_TOPIC_RE.search(cleaned):
            return RouteDecision(
                intent=QueryIntent.OUT_OF_SCOPE,
                matched_scheme=None,
                reason="Factual question refers to a scheme outside the 10 indexed funds.",
            )

        return RouteDecision(
            intent=QueryIntent.OUT_OF_SCOPE,
            matched_scheme=None,
            reason="Query outside mutual fund facts scope.",
        )
