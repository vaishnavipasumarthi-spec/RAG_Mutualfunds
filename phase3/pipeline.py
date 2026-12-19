"""End-to-end Phase 3 RAG pipeline: PII Gate -> Policy Router -> Hybrid Retrieval -> Groq -> Verifier."""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field

from config.settings import load_sources_registry
from ingestion.parser import SchemeFactRecord
from phase2.resolver import _DISTINCTIVE_CONCEPT_TOKENS, _core_tokens
from phase2.retriever import HybridRetriever
from phase3.pii import detect_pii
from phase3.router import PolicyRouter, QueryIntent
from phase3.synthesizer import GroqSynthesizer, deterministic_fallback
from phase3.verifier import DEFAULT_EDUCATIONAL_URL, verify_and_format


class ChatResponse(BaseModel):
    """Structured response returned by the Phase 3 RAG pipeline."""

    answer: str
    source_url: str
    source_urls: List[str] = Field(default_factory=list)
    last_updated: str
    formatted_text: str
    intent: str
    matched_scheme_id: Optional[str] = None
    matched_scheme_ids: List[str] = Field(default_factory=list)
    used_groq: bool = False
    model_name: str = "policy-template"
    api_calls_made: int = 0
    sentence_count: int = 1


def _covers_all_matched_schemes(answer_text: str, records: List[SchemeFactRecord]) -> bool:
    """Verify that a multi-scheme answer mentions every matched scheme's distinguishing category."""
    if len(records) <= 1:
        return True
    answer_tokens = set(_core_tokens(answer_text))
    for rec in records:
        rec_distinct = set(_core_tokens(rec.scheme_name)) & _DISTINCTIVE_CONCEPT_TOKENS
        if rec_distinct and not (answer_tokens & rec_distinct):
            return False
    return True


class MutualFundFAQPipeline:
    """Facts-only, zero-PII RAG pipeline backed by Phase 2 hybrid retrieval and Groq."""

    def __init__(
        self,
        retriever: Optional[HybridRetriever] = None,
        router: Optional[PolicyRouter] = None,
        synthesizer: Optional[GroqSynthesizer] = None,
    ) -> None:
        self.retriever = retriever or HybridRetriever()
        self.router = router or PolicyRouter(resolver=self.retriever.resolver)
        self.synthesizer = synthesizer or GroqSynthesizer()
        self._allowed_domains = load_sources_registry().allowed_domains

    def _default_freshness(self) -> Optional[str]:
        schemes = self.retriever.exact_store.list_schemes()
        if schemes:
            return max(s.scraped_at for s in schemes)
        return None

    def answer_query(self, query: str) -> ChatResponse:
        """Process a user query through PII detection, policy routing, RAG, and verification."""
        # 1. Pre-LLM PII Gate (zero storage, zero logging)
        pii_check = detect_pii(query)
        if pii_check.has_pii:
            verified = verify_and_format(
                draft_text=(
                    "For your privacy, please do not share personal details such as PAN, Aadhaar, "
                    "account numbers, OTPs, emails, or phone numbers. This assistant answers "
                    "general factual mutual fund questions only without storing personal data."
                ),
                source_url=DEFAULT_EDUCATIONAL_URL,
                last_updated=self._default_freshness(),
                allowed_domains=self._allowed_domains,
            )
            return ChatResponse(
                answer=verified.answer,
                source_url=verified.source_url,
                source_urls=[verified.source_url],
                last_updated=verified.last_updated,
                formatted_text=verified.formatted_text,
                intent="PII_BLOCKED",
                sentence_count=verified.sentence_count,
            )

        # 2. Policy & Intent Router
        decision = self.router.route(query)
        matched_ids = [m.scheme_id for m in decision.matched_schemes]
        if not matched_ids and decision.matched_scheme:
            matched_ids = [decision.matched_scheme.scheme_id]
        matched_id = ", ".join(matched_ids) if matched_ids else None

        if decision.intent == QueryIntent.ADVISORY_OPINION:
            verified = verify_and_format(
                draft_text=(
                    "I provide factual mutual fund information only and cannot offer investment "
                    "advice or buy/sell recommendations. Please review official investor education "
                    "resources or consult a SEBI-registered investment adviser."
                ),
                source_url=DEFAULT_EDUCATIONAL_URL,
                last_updated=self._default_freshness(),
                allowed_domains=self._allowed_domains,
            )
            return ChatResponse(
                answer=verified.answer,
                source_url=verified.source_url,
                source_urls=[verified.source_url],
                last_updated=verified.last_updated,
                formatted_text=verified.formatted_text,
                intent=decision.intent.value,
                matched_scheme_id=matched_id,
                matched_scheme_ids=matched_ids,
                sentence_count=verified.sentence_count,
            )

        if decision.intent == QueryIntent.PERFORMANCE_CLAIM:
            scheme_url = DEFAULT_EDUCATIONAL_URL
            freshness = self._default_freshness()
            if decision.matched_scheme:
                rec = self.retriever.exact_store.get_scheme(decision.matched_scheme.scheme_id)
                if rec is not None:
                    scheme_url = rec.source_url
                    freshness = rec.scraped_at
            verified = verify_and_format(
                draft_text=(
                    "I do not compute or compare historical returns or performance metrics. "
                    "You can view official scheme disclosures and factsheets directly on the "
                    "linked public page."
                ),
                source_url=scheme_url,
                last_updated=freshness,
                allowed_domains=self._allowed_domains,
            )
            return ChatResponse(
                answer=verified.answer,
                source_url=verified.source_url,
                source_urls=[verified.source_url],
                last_updated=verified.last_updated,
                formatted_text=verified.formatted_text,
                intent=decision.intent.value,
                matched_scheme_id=matched_id,
                matched_scheme_ids=matched_ids,
                sentence_count=verified.sentence_count,
            )

        if decision.intent == QueryIntent.OUT_OF_SCOPE:
            verified = verify_and_format(
                draft_text=(
                    "I can only answer factual questions about the 10 indexed INDMoney mutual fund "
                    "schemes and general mutual fund FAQs such as ELSS lock-in or downloading "
                    "capital-gains statements. Please check official public resources for other schemes."
                ),
                source_url=DEFAULT_EDUCATIONAL_URL,
                last_updated=self._default_freshness(),
                allowed_domains=self._allowed_domains,
            )
            return ChatResponse(
                answer=verified.answer,
                source_url=verified.source_url,
                source_urls=[verified.source_url],
                last_updated=verified.last_updated,
                formatted_text=verified.formatted_text,
                intent=decision.intent.value,
                sentence_count=verified.sentence_count,
            )

        # 3. Phase 2 Hybrid Retrieval + Phase 3 Groq Synthesis + Output Verification
        evidence = self.retriever.retrieve(query, top_k=4)
        synthesis = self.synthesizer.synthesize(query, evidence)
        fallback_text = deterministic_fallback(evidence) if evidence.chunks else None

        verified = verify_and_format(
            draft_text=synthesis.draft_text,
            source_url=evidence.primary_source_url,
            last_updated=evidence.last_updated or self._default_freshness(),
            allowed_domains=self._allowed_domains,
            fallback_safe_text=fallback_text,
        )

        # Ensure multi-fund queries (e.g., "nav of Axis fund") never drop one of the matched funds
        if fallback_text and not _covers_all_matched_schemes(
            verified.answer, evidence.scheme_records
        ):
            verified = verify_and_format(
                draft_text=fallback_text,
                source_url=evidence.primary_source_url,
                last_updated=evidence.last_updated or self._default_freshness(),
                allowed_domains=self._allowed_domains,
                fallback_safe_text=fallback_text,
            )

        ev_ids = [m.scheme_id for m in evidence.matched_schemes] or matched_ids
        ev_id_str = ", ".join(ev_ids) if ev_ids else matched_id
        ev_urls = evidence.source_urls or [verified.source_url]

        return ChatResponse(
            answer=verified.answer,
            source_url=verified.source_url,
            source_urls=ev_urls,
            last_updated=verified.last_updated,
            formatted_text=verified.formatted_text,
            intent=decision.intent.value,
            matched_scheme_id=ev_id_str,
            matched_scheme_ids=ev_ids,
            used_groq=synthesis.used_groq,
            model_name=synthesis.model_name,
            api_calls_made=synthesis.api_calls_made,
            sentence_count=verified.sentence_count,
        )
