"""Grounded answer synthesis via Groq API with deterministic offline fallback."""

from __future__ import annotations

import os
from typing import Any, List, Optional
from dotenv import load_dotenv
from pydantic import BaseModel

from config.settings import PROJECT_ROOT
from phase2.retriever import RetrievedEvidence

try:
    from groq import Groq
except ImportError:  # pragma: no cover - optional runtime guard
    Groq = None  # type: ignore[assignment]


DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"

SYSTEM_PROMPT = (
    "You are a Mutual Fund Facts-Only FAQ assistant. "
    "Answer the user's question using ONLY the provided factual context. "
    "Follow these strict rules:\n"
    "1. Provide facts only. Never give investment advice, recommendations, or buy/sell opinions.\n"
    "2. Never compute, estimate, or compare returns or historical performance.\n"
    "3. Keep your answer to AT MOST 3 concise sentences.\n"
    "4. Do NOT include any URLs or links in your answer text (the system attaches the verified source link).\n"
    "5. If the requested fact is not present in the provided context, state clearly that it is unavailable in the retrieved facts.\n"
    "6. If multiple matched schemes are listed in the context, state the requested factual value for EACH matched scheme clearly by its scheme name within the 3-sentence limit."
)


class SynthesisResult(BaseModel):
    """Draft answer returned by the synthesizer before output verification."""

    draft_text: str
    used_groq: bool
    model_name: str
    api_calls_made: int = 0


def _build_context_block(evidence: RetrievedEvidence) -> str:
    """Format retrieved chunks and canonical attributes into a concise grounding prompt."""
    lines: List[str] = []
    if len(evidence.scheme_records) == 1:
        lines.append(f"Matched Scheme: {evidence.scheme_records[0].scheme_name}")
    elif len(evidence.scheme_records) > 1:
        names = "; ".join(r.scheme_name for r in evidence.scheme_records)
        lines.append(
            f"Matched Schemes ({len(evidence.scheme_records)} - report facts for ALL of them): {names}"
        )

    for idx, chunk in enumerate(evidence.chunks, start=1):
        scheme_tag = f" | scheme={chunk.scheme_name}" if chunk.scheme_name else ""
        lines.append(f"[Fact {idx}{scheme_tag} | topic={chunk.topic}] {chunk.text}")
    return "\n".join(lines)


def deterministic_fallback(evidence: RetrievedEvidence) -> str:
    """Build a concise <=3 sentence factual answer directly from top retrieved chunks."""
    if not evidence.chunks:
        return "The requested factual details are not available in the indexed sources."

    if len(evidence.scheme_records) > 1:
        per_scheme_texts: List[str] = []
        for rec in evidence.scheme_records[:3]:
            chunk_for_scheme = next(
                (c.text.strip() for c in evidence.chunks if c.scheme_id == rec.scheme_id and c.text.strip()),
                None,
            )
            if chunk_for_scheme:
                per_scheme_texts.append(chunk_for_scheme)
        if per_scheme_texts:
            return " ".join(per_scheme_texts)[:700].strip()

    selected = [chunk.text.strip() for chunk in evidence.chunks[:2] if chunk.text.strip()]
    joined = " ".join(selected)
    return joined[:500].strip()


class GroqSynthesizer:
    """Synthesizes concise <=3 sentence factual answers using the Groq API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        client: Optional[Any] = None,
    ) -> None:
        load_dotenv(PROJECT_ROOT / ".env")
        self.api_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY", "").strip()
        self.model = model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
        self._client = client

    def _get_client(self) -> Optional[Any]:
        if self._client is not None:
            return self._client
        if not self.api_key or Groq is None or self.api_key == "your_groq_api_key_here":
            return None
        # max_retries=0 guarantees strictly 1 Groq API call per question (no hidden retries).
        self._client = Groq(api_key=self.api_key, max_retries=0)
        return self._client

    def synthesize(self, query: str, evidence: RetrievedEvidence) -> SynthesisResult:
        """Generate a grounded <=3 sentence draft answer from RetrievedEvidence."""
        if not evidence.chunks:
            return SynthesisResult(
                draft_text="The requested factual details are not available in the current sources.",
                used_groq=False,
                model_name="fallback",
            )

        client = self._get_client()
        if client is None:
            return SynthesisResult(
                draft_text=deterministic_fallback(evidence),
                used_groq=False,
                model_name="deterministic-fallback",
            )

        context_block = _build_context_block(evidence)
        if len(evidence.scheme_records) > 1:
            scheme_names = ", ".join(r.scheme_name for r in evidence.scheme_records)
            instruction = (
                f"Multiple indexed schemes match this question ({scheme_names}). "
                "Provide the requested factual value for EACH matched scheme by name within "
                "at most 3 concise sentences total (use 1 sentence per scheme, do not omit any "
                "matched scheme, no URLs, no advice, no return comparisons):"
            )
        else:
            instruction = (
                "Answer in at most 3 concise sentences using only the facts above "
                "(no URLs, no advice, no returns):"
            )

        user_prompt = (
            f"Factual Context:\n{context_block}\n\n"
            f"User Question: {query}\n\n"
            f"{instruction}"
        )

        try:
            completion = client.chat.completions.create(
                model=self.model,
                temperature=0.0,
                max_tokens=240,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = (completion.choices[0].message.content or "").strip()
            if not content:
                return SynthesisResult(
                    draft_text=deterministic_fallback(evidence),
                    used_groq=False,
                    model_name="deterministic-fallback",
                    api_calls_made=1,
                )
            return SynthesisResult(
                draft_text=content,
                used_groq=True,
                model_name=self.model,
                api_calls_made=1,
            )
        except Exception:
            return SynthesisResult(
                draft_text=deterministic_fallback(evidence),
                used_groq=False,
                model_name="deterministic-fallback",
                api_calls_made=1,
            )
