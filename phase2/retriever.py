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
    ("nav", re.compile(r"\b(nav|net\s+asset\s+value)\b", re.I)),
    ("inception_date", re.compile(r"\b(inception\s*date|launch\s*date|when\s+was.+launched)\b", re.I)),
    ("turnover", re.compile(r"\b(turnover)\b", re.I)),
    ("fund_manager", re.compile(r"\b(fund\s+manager|who\s+manages|managed\s+by)\b", re.I)),
    ("investment_objective", re.compile(r"\b(investment\s+objective|scheme\s+objective)\b", re.I)),
    ("holdings", re.compile(r"\b(holdings|top\s+stocks|portfolio\s+allocation|sectors?)\b", re.I)),
    ("taxation", re.compile(r"\b(tax|taxation|stcg|ltcg|capital\s+gains?\s+tax)\b", re.I)),
    ("about_fund", re.compile(r"\b(about\s+(?:the\s+)?fund|about\s+(?:this\s+)?scheme|overview)\b", re.I)),
    ("expense_ratio", re.compile(r"\b(expense\s*ratio|ter|total\s*expense)\b", re.I)),
    ("exit_load", re.compile(r"\b(exit\s*load|redemption\s*charge)\b", re.I)),
    ("min_sip", re.compile(r"\b(min(?:imum)?\s*sip|sip\s*amount)\b", re.I)),
    ("min_lumpsum", re.compile(r"\b(min(?:imum)?\s*lump\s*sum|lumpsum|min(?:imum)?\s*investment)\b", re.I)),
    ("riskometer", re.compile(r"\b(riskometer|risk\s*level|risk\s*profile|risk\s*grade)\b", re.I)),
    ("benchmark", re.compile(r"\b(benchmark|index)\b", re.I)),
    ("capital_gains_statement", re.compile(r"\b(capital\s*gains?|cas|statement|tax\s*statement)\b", re.I)),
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
        """Resolve scheme entity if present, then retrieve grounded chunks and records."""
        topic_hint = detect_topic_hint(query)
        matched_schemes = self.resolver.resolve(query, top_k=2)

        scheme_records: List[SchemeFactRecord] = []
        collected_chunks: Dict[str, FactChunk] = {}

        if matched_schemes:
            primary_match = matched_schemes[0]
            record = self.exact_store.get_scheme(primary_match.scheme_id)
            if record is not None:
                scheme_records.append(record)

            # 1. Exact topic chunk if topic hint matched
            if topic_hint:
                for chunk in self.exact_store.get_chunks(
                    scheme_id=primary_match.scheme_id,
                    topic=topic_hint,
                ):
                    collected_chunks[chunk.chunk_id] = chunk

            # 2. Vector similarity search strictly scoped to the resolved scheme_id
            for chunk, _score in self.vector_store.search(
                query=query,
                top_k=top_k,
                scheme_id=primary_match.scheme_id,
            ):
                collected_chunks.setdefault(chunk.chunk_id, chunk)

            # 3. Always include summary chunk as fallback grounding if still sparse
            if len(collected_chunks) < 2:
                for chunk in self.exact_store.get_chunks(
                    scheme_id=primary_match.scheme_id,
                    topic="summary",
                ):
                    collected_chunks.setdefault(chunk.chunk_id, chunk)
        else:
            # General / procedural FAQ query (e.g., ELSS lock-in, capital-gains statement)
            # Rank by vector similarity within the matched general topic first so long pages
            # surface the exact relevant section (e.g., ELSS inside AMFI's categorization page).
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

            # Fallback across all chunks only if no general chunks matched
            if not collected_chunks:
                for chunk, _score in self.vector_store.search(query=query, top_k=top_k):
                    collected_chunks.setdefault(chunk.chunk_id, chunk)

        chunks_list = list(collected_chunks.values())[:top_k]

        primary_source_url: Optional[str] = None
        last_updated: Optional[str] = None
        if scheme_records:
            primary_source_url = scheme_records[0].source_url
            last_updated = scheme_records[0].scraped_at
        elif chunks_list:
            primary_source_url = chunks_list[0].source_url
            last_updated = chunks_list[0].scraped_at

        return RetrievedEvidence(
            query=query,
            detected_topic=topic_hint,
            matched_schemes=matched_schemes,
            scheme_records=scheme_records,
            chunks=chunks_list,
            primary_source_url=primary_source_url,
            last_updated=last_updated,
        )
