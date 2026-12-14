"""Dual local index: SQLite exact metadata store + persistent local vector store."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Dict, List, Optional, Tuple

import numpy as np

from config.settings import DATA_DIR
from ingestion.parser import SchemeFactRecord
from phase2.chunker import FactChunk


DEFAULT_INDEX_DB_PATH = DATA_DIR / "index" / "phase2_index.db"
DEFAULT_VECTOR_DIR = DATA_DIR / "vector_db"

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _extract_features(text: str) -> List[str]:
    """Extract normalized word unigrams, bigrams, and char 3-grams for hybrid similarity."""
    lower = text.lower()
    words = _TOKEN_RE.findall(lower)
    features = list(words)
    features.extend(f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
    for word in words:
        if len(word) >= 3:
            features.extend(f"#{word[i : i + 3]}" for i in range(len(word) - 2))
    return features


class ExactSchemeStore:
    """SQLite-backed exact lookup store for canonical scheme records and chunks."""

    def __init__(self, db_path: Path = DEFAULT_INDEX_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS schemes (
                    scheme_id TEXT PRIMARY KEY,
                    scheme_name TEXT NOT NULL,
                    amc_name TEXT NOT NULL,
                    aliases_json TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    scraped_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    scheme_id TEXT,
                    scheme_name TEXT,
                    topic TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    text TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    scraped_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_scheme_id ON chunks(scheme_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_source_type ON chunks(source_type);
                CREATE INDEX IF NOT EXISTS idx_chunks_topic ON chunks(topic);
                """
            )

    def replace_all(
        self,
        schemes: List[SchemeFactRecord],
        chunks: List[FactChunk],
    ) -> None:
        """Atomically refresh schemes and chunks tables."""
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM schemes")

            conn.executemany(
                """
                INSERT INTO schemes (
                    scheme_id, scheme_name, amc_name, aliases_json,
                    record_json, source_url, scraped_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        s.scheme_id,
                        s.scheme_name,
                        s.amc_name,
                        json.dumps(s.aliases, ensure_ascii=False),
                        s.model_dump_json(),
                        s.source_url,
                        s.scraped_at,
                    )
                    for s in schemes
                ],
            )

            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, scheme_id, scheme_name,
                    topic, source_type, text, source_url, scraped_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.scheme_id,
                        c.scheme_name,
                        c.topic,
                        c.source_type,
                        c.text,
                        c.source_url,
                        c.scraped_at,
                    )
                    for c in chunks
                ],
            )

    def get_scheme(self, scheme_id: str) -> Optional[SchemeFactRecord]:
        """Return canonical SchemeFactRecord by exact scheme_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT record_json FROM schemes WHERE scheme_id = ?",
                (scheme_id,),
            ).fetchone()
        if not row:
            return None
        return SchemeFactRecord.model_validate_json(row["record_json"])

    def list_schemes(self) -> List[SchemeFactRecord]:
        """Return all indexed SchemeFactRecord items."""
        with self._connect() as conn:
            rows = conn.execute("SELECT record_json FROM schemes ORDER BY scheme_id").fetchall()
        return [SchemeFactRecord.model_validate_json(r["record_json"]) for r in rows]

    def get_chunks(
        self,
        scheme_id: Optional[str] = None,
        source_type: Optional[str] = None,
        topic: Optional[str] = None,
    ) -> List[FactChunk]:
        """Query chunks by exact metadata filters."""
        clauses: List[str] = []
        params: List[str] = []
        if scheme_id is not None:
            clauses.append("scheme_id = ?")
            params.append(scheme_id)
        if source_type is not None:
            clauses.append("source_type = ?")
            params.append(source_type)
        if topic is not None:
            clauses.append("topic = ?")
            params.append(topic)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM chunks {where_sql}", params).fetchall()
        return [FactChunk(**dict(row)) for row in rows]


class LocalVectorStore:
    """Persistent NumPy TF-IDF + char-ngram cosine vector store with metadata filtering."""

    def __init__(self, vector_dir: Path = DEFAULT_VECTOR_DIR) -> None:
        self.vector_dir = vector_dir
        self.vector_dir.mkdir(parents=True, exist_ok=True)
        self.matrix_path = self.vector_dir / "vectors.npz"
        self.meta_path = self.vector_dir / "metadata.json"

        self._vocab: Dict[str, int] = {}
        self._idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self._matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._chunks: List[FactChunk] = []

        if self.matrix_path.exists() and self.meta_path.exists():
            self._load()

    def build_and_persist(self, chunks: List[FactChunk]) -> None:
        """Fit TF-IDF feature vectors over chunks and persist to disk."""
        self._chunks = list(chunks)
        if not chunks:
            self._vocab = {}
            self._idf = np.zeros(0, dtype=np.float32)
            self._matrix = np.zeros((0, 0), dtype=np.float32)
            self._save()
            return

        doc_features = [_extract_features(c.text) for c in chunks]
        df: Dict[str, int] = {}
        for feats in doc_features:
            for term in set(feats):
                df[term] = df.get(term, 0) + 1

        self._vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
        n_docs = len(chunks)
        n_terms = len(self._vocab)

        self._idf = np.zeros(n_terms, dtype=np.float32)
        for term, idx in self._vocab.items():
            self._idf[idx] = math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0

        matrix = np.zeros((n_docs, n_terms), dtype=np.float32)
        for row_idx, feats in enumerate(doc_features):
            if not feats:
                continue
            counts: Dict[int, int] = {}
            for term in feats:
                col_idx = self._vocab[term]
                counts[col_idx] = counts.get(col_idx, 0) + 1
            for col_idx, cnt in counts.items():
                matrix[row_idx, col_idx] = (1.0 + math.log(cnt)) * self._idf[col_idx]
            norm = float(np.linalg.norm(matrix[row_idx]))
            if norm > 0.0:
                matrix[row_idx] /= norm

        self._matrix = matrix
        self._save()

    def _save(self) -> None:
        np.savez_compressed(self.matrix_path, matrix=self._matrix, idf=self._idf)
        payload = {
            "vocab": self._vocab,
            "chunks": [c.model_dump() for c in self._chunks],
        }
        self.meta_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _load(self) -> None:
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self._vocab = {str(k): int(v) for k, v in meta.get("vocab", {}).items()}
        self._chunks = [FactChunk(**c) for c in meta.get("chunks", [])]
        arrays = np.load(self.matrix_path)
        self._matrix = arrays["matrix"]
        self._idf = arrays["idf"]

    def _vectorize_query(self, query: str) -> np.ndarray:
        if not self._vocab:
            return np.zeros(0, dtype=np.float32)
        vec = np.zeros(len(self._vocab), dtype=np.float32)
        counts: Dict[int, int] = {}
        for term in _extract_features(query):
            col_idx = self._vocab.get(term)
            if col_idx is not None:
                counts[col_idx] = counts.get(col_idx, 0) + 1
        for col_idx, cnt in counts.items():
            vec[col_idx] = (1.0 + math.log(cnt)) * self._idf[col_idx]
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def search(
        self,
        query: str,
        top_k: int = 4,
        scheme_id: Optional[str] = None,
        source_type: Optional[str] = None,
        topic: Optional[str] = None,
    ) -> List[Tuple[FactChunk, float]]:
        """Search vector store with optional exact metadata filtering."""
        if not self._chunks or self._matrix.size == 0:
            return []

        q_vec = self._vectorize_query(query)
        if q_vec.size == 0 or float(np.linalg.norm(q_vec)) == 0.0:
            return []

        scores = self._matrix @ q_vec
        candidates: List[Tuple[FactChunk, float]] = []
        for idx, chunk in enumerate(self._chunks):
            if scheme_id is not None and chunk.scheme_id != scheme_id:
                continue
            if source_type is not None and chunk.source_type != source_type:
                continue
            if topic is not None and chunk.topic != topic:
                continue
            candidates.append((chunk, float(scores[idx])))

        candidates.sort(key=lambda item: item[1], reverse=True)
        return candidates[:top_k]
