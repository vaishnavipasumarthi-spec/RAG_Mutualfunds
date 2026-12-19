"""Hybrid retriever combining scheme entity resolution, SQLite exact lookup, and vector search."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from ingestion.parser import SchemeFactRecord
from phase2.chunker import FactChunk
from phase2.resolver import SchemeEntityResolver, SchemeMatch
from phase2.store import ExactSchemeStore, LocalVectorStore


TOPIC_HINTS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("aum", re.compile(r"\b(aum|assets\s+under\s+management|fund\s+size|corpus)\b", re.I)),
    ("nav", re.compile(r"\b(navs?|net\s+asset\s+values?)\b", re.I)),
    ("inception_date", re.compile(r"\b(inception\s*dates?|launch\s*dates?|when\s+was.+launched)\b", re.I)),
    ("turnover", re.compile(r"\b(turnover)\b", re.I)),
    ("fund_manager", re.compile(r"\b(fund\s+managers?|who\s+manages|managed\s+by)\b", re.I)),
    ("investment_objective", re.compile(r"\b(investment\s+objectives?|scheme\s+objectives?)\b", re.I)),
    ("holdings", re.compile(r"\b(holdings|top\s+stocks|portfolio\s+allocation|sectors?)\b", re.I)),
    ("taxation", re.compile(r"\b(tax|taxation|stcg|ltcg|capital\s+gains?\s+tax)\b", re.I)),
    ("about_fund", re.compile(r"\b(about\s+(?:the\s+)?funds?|about\s+(?:this\s+)?schemes?|overview)\b", re.I)),
    ("expense_ratio", re.compile(r"\b(expense\s*ratios?|ter|total\s*expense)\b", re.I)),
    ("exit_load", re.compile(r"\b(exit\s*loads?|redemption\s*charges?)\b", re.I)),
    ("min_sip", re.compile(r"\b(min(?:imum)?\s*sip|sip\s*amounts?)\b", re.I)),
    ("min_lumpsum", re.compile(r"\b(min(?:imum)?\s*lump\s*sum|lumpsum|min(?:imum)?\s*investments?)\b", re.I)),
    ("riskometer", re.compile(r"\b(riskometer|risk\s*levels?|risk\s*profiles?|risk\s*grades?)\b", re.I)),
    ("benchmark", re.compile(r"\b(benchmarks?|index)\b", re.I)),
    ("capital_gains_statement", re.compile(r"\b(capital\s*gains?|cas|statements?|tax\s*statements?)\b", re.I)),
    ("elss_lock_in", re.compile(r"\b(elss|tax\s*saver)\b", re.I)),
    ("lock_in_period", re.compile(r"\b(lock[\s-]*in)\b", re.I)),
)


class RetrievedEvidence(BaseModel):
    """Structured retrieval bundle passed to Phase 3 generation."""

    query: str
    detected_topic: Optional[str] = None
    matched_schemes: List[SchemeMatch] = Field(default_factory=list)
    scheme_records: List[SchemeFactRecord] = Field(default_factory=list)
    chunks: List[FactChunk] = Field(default_factory=list)
    primary_source_url: Optional[str] = None
    source_urls: List[str] = Field(default_factory=list)
    last_updated: Optional[str] = None


def detect_topic_hint(query: str) -> Optional[str]:
    """Identify the primary factual attribute or FAQ topic requested by the query."""
    for topic, pattern in TOPIC_HINTS:
        if pattern.search(query):
            return topic
    return None


class HybridRetriever:
    """Combines exact scheme lookup with metadata-filtered vector retrieval."""

    def __init__(
        self,
        exact_store: Optional[ExactSchemeStore] = None,
        vector_store: Optional[LocalVectorStore] = None,
        resolver: Optional[SchemeEntityResolver] = None,
    ) -> None:
        self.exact_store = exact_store or ExactSchemeStore()
        self.vector_store = vector_store or LocalVectorStore()
        self.resolver = resolver or SchemeEntityResolver()

    def retrieve(self, query: str, top_k: int = 4) -> RetrievedEvidence:
        """Resolve active scheme entities if present, then retrieve balanced grounded chunks."""
        topic_hint = detect_topic_hint(query)
        active_schemes = self.resolver.resolve_active(query)

        scheme_records: List[SchemeFactRecord] = []
        collected_chunks: Dict[str, FactChunk] = {}

        if active_schemes:
            # Pass 1: Load canonical records and place each scheme's exact topic (or summary) chunk first
            per_scheme_vector_hits: List[List[FactChunk]] = []
            for match in active_schemes:
                record = self.exact_store.get_scheme(match.scheme_id)
                if record is not None:
                    scheme_records.append(record)

                added_exact = False
                if topic_hint:
                    for chunk in self.exact_store.get_chunks(
                        scheme_id=match.scheme_id,
                        topic=topic_hint,
                    ):
                        collected_chunks.setdefault(chunk.chunk_id, chunk)
                        added_exact = True

                if not added_exact:
                    for chunk in self.exact_store.get_chunks(
                        scheme_id=match.scheme_id,
                        topic="summary",
                    ):
                        collected_chunks.setdefault(chunk.chunk_id, chunk)

                hits = [
                    chunk
                    for chunk, _score in self.vector_store.search(
                        query=query,
                        top_k=top_k,
                        scheme_id=match.scheme_id,
                    )
                ]
                per_scheme_vector_hits.append(hits)

            # Pass 2: Interleave vector hits round-robin across all active schemes
            max_hits = max((len(h) for h in per_scheme_vector_hits), default=0)
            for rank_idx in range(max_hits):
                for hits in per_scheme_vector_hits:
                    if rank_idx < len(hits):
                        chunk = hits[rank_idx]
                        collected_chunks.setdefault(chunk.chunk_id, chunk)

            # Pass 3: Ensure single-scheme queries still have summary grounding when sparse
            if len(active_schemes) == 1 and len(collected_chunks) < 2:
                for chunk in self.exact_store.get_chunks(
                    scheme_id=active_schemes[0].scheme_id,
                    topic="summary",
                ):
                    collected_chunks.setdefault(chunk.chunk_id, chunk)
        else:
            # General / procedural FAQ query (e.g., ELSS lock-in, capital-gains statement)
            if topic_hint:
                for chunk, _score in self.vector_store.search(
                    query=query,
                    top_k=top_k,
                    source_type="general",
                    topic=topic_hint,
                ):
                    collected_chunks.setdefault(chunk.chunk_id, chunk)

            for chunk, _score in self.vector_store.search(
                query=query,
                top_k=top_k,
                source_type="general",
            ):
                collected_chunks.setdefault(chunk.chunk_id, chunk)

            if topic_hint and len(collected_chunks) < top_k:
                for chunk in self.exact_store.get_chunks(
                    source_type="general",
                    topic=topic_hint,
                )[:top_k]:
                    collected_chunks.setdefault(chunk.chunk_id, chunk)

            if not collected_chunks:
                for chunk, _score in self.vector_store.search(query=query, top_k=top_k):
                    collected_chunks.setdefault(chunk.chunk_id, chunk)

        effective_k = max(top_k, len(active_schemes) * 2)
        chunks_list = list(collected_chunks.values())[:effective_k]

        source_urls: List[str] = []
        primary_source_url: Optional[str] = None
        last_updated: Optional[str] = None

        if scheme_records:
            for rec in scheme_records:
                if rec.source_url not in source_urls:
                    source_urls.append(rec.source_url)
            primary_source_url = source_urls[0] if source_urls else None
            last_updated = max(r.scraped_at for r in scheme_records)
        elif chunks_list:
            for chunk in chunks_list:
                if chunk.source_url not in source_urls:
                    source_urls.append(chunk.source_url)
            primary_source_url = chunks_list[0].source_url
            last_updated = chunks_list[0].scraped_at

        return RetrievedEvidence(
            query=query,
            detected_topic=topic_hint,
            matched_schemes=active_schemes,
            scheme_records=scheme_records,
            chunks=chunks_list,
            primary_source_url=primary_source_url,
            source_urls=source_urls,
            last_updated=last_updated,
        )
