"""Local dense retrieval helpers for BGE-M3 embeddings."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np


MODEL_NAME = "BAAI/bge-m3"
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
DEFAULT_MAX_LENGTH = 512
NORMALIZATION_EPSILON = 1e-12

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)


class SentenceEncoder(Protocol):
    max_seq_length: int

    def half(self) -> SentenceEncoder: ...

    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> np.ndarray: ...


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """Return a float32 matrix whose rows have unit L2 norm."""
    values = np.asarray(embeddings, dtype=np.float32)
    if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
        raise ValueError("Embedding harus berupa matriks 2D yang tidak kosong.")
    if not np.isfinite(values).all():
        raise ValueError("Embedding mengandung nilai non-finite.")

    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= NORMALIZATION_EPSILON):
        raise ValueError("Embedding tidak boleh memiliki norma L2 nol atau non-finite.")
    return np.ascontiguousarray(values / norms, dtype=np.float32)


def min_max_normalize(scores: np.ndarray, epsilon: float = NORMALIZATION_EPSILON) -> np.ndarray:
    """Normalize one query's score vector to [0, 1]."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("Skor harus berupa array 1D.")
    if not np.isfinite(values).all():
        raise ValueError("Skor mengandung nilai non-finite.")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Epsilon harus bernilai positif dan finite.")
    if not values.size:
        return values.copy()
    return (values - values.min()) / (values.max() - values.min() + epsilon)


def convex_fusion(
    dense_scores: np.ndarray,
    bm25_scores: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Fuse min-max-normalized scores using alpha*dense + (1-alpha)*BM25."""
    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("Alpha harus berada pada rentang 0 sampai 1.")
    dense_values = np.asarray(dense_scores)
    bm25_values = np.asarray(bm25_scores)
    if dense_values.ndim != 1 or bm25_values.ndim != 1:
        raise ValueError("Skor dense dan BM25 harus berupa array 1D.")
    if dense_values.shape != bm25_values.shape:
        raise ValueError("Panjang skor dense dan BM25 harus sama.")

    return alpha * min_max_normalize(dense_values) + (1.0 - alpha) * min_max_normalize(
        bm25_values
    )


def reciprocal_rank_fusion(
    dense_scores: np.ndarray,
    bm25_scores: np.ndarray,
    rrf_constant: int = 60,
    top_k: int = 100,
) -> np.ndarray:
    """Fuse the top-k dense and BM25 rankings with reciprocal rank fusion."""
    dense_values = np.asarray(dense_scores, dtype=np.float64)
    bm25_values = np.asarray(bm25_scores, dtype=np.float64)
    if dense_values.ndim != 1 or bm25_values.ndim != 1:
        raise ValueError("Skor dense dan BM25 harus berupa array 1D.")
    if dense_values.shape != bm25_values.shape:
        raise ValueError("Panjang skor dense dan BM25 harus sama.")
    if not np.isfinite(dense_values).all() or not np.isfinite(bm25_values).all():
        raise ValueError("Skor mengandung nilai non-finite.")
    if rrf_constant < 0:
        raise ValueError("Konstanta RRF tidak boleh negatif.")
    if top_k <= 0:
        raise ValueError("top_k harus lebih besar dari nol.")

    limit = min(top_k, dense_values.size)
    fused = np.zeros(dense_values.size, dtype=np.float64)
    for scores in (dense_values, bm25_values):
        ranked_docs = np.argsort(-scores, kind="stable")[:limit]
        ranks = np.arange(1, limit + 1, dtype=np.float64)
        fused[ranked_docs] += 1.0 / (rrf_constant + ranks)
    return fused


def clean_query_text(query: str) -> str:
    """Remove URLs and normalize whitespace without lexical preprocessing."""
    return re.sub(r"\s+", " ", _URL_RE.sub(" ", query)).strip()


def _validated_doc_ids(values: Sequence[object]) -> tuple[int | str, ...]:
    doc_ids: list[int | str] = []
    for value in values:
        if isinstance(value, np.integer):
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise ValueError("doc_id harus berupa integer atau string.")
        doc_ids.append(value)
    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError("Daftar doc_id mengandung duplikat.")
    return tuple(doc_ids)


class DenseIndex:
    """A normalized dense index loaded from a NumPy matrix and JSON metadata."""

    def __init__(
        self,
        embeddings: np.ndarray,
        doc_ids: tuple[int | str, ...],
        model_name: str,
        model_revision: str,
        max_length: int,
    ) -> None:
        self.embeddings = embeddings
        self.doc_ids = doc_ids
        self.model_name = model_name
        self.model_revision = model_revision
        self.max_length = max_length

    @classmethod
    def load(
        cls,
        embeddings_path: str | Path,
        metadata_path: str | Path,
        expected_doc_ids: Sequence[object] | None = None,
    ) -> DenseIndex:
        with Path(metadata_path).open("r", encoding="utf-8") as file:
            metadata = json.load(file)
        if not isinstance(metadata, dict):
            raise ValueError("Metadata dense harus berupa objek JSON.")

        required = {
            "model_name",
            "model_revision",
            "dimension",
            "max_length",
            "created_at",
            "doc_ids",
        }
        missing = required.difference(metadata)
        if missing:
            raise ValueError(f"Metadata dense tidak memiliki field: {sorted(missing)}.")

        doc_ids = _validated_doc_ids(metadata["doc_ids"])
        if expected_doc_ids is not None and doc_ids != _validated_doc_ids(expected_doc_ids):
            raise ValueError("Urutan doc_id metadata tidak sama dengan urutan koleksi.")

        embeddings = np.load(embeddings_path, mmap_mode="r", allow_pickle=False)
        if embeddings.dtype != np.float32:
            raise ValueError("Matriks embedding harus bertipe float32.")
        if embeddings.ndim != 2 or not embeddings.shape[0] or not embeddings.shape[1]:
            raise ValueError("Matriks embedding harus berupa matriks 2D yang tidak kosong.")
        if embeddings.shape[0] != len(doc_ids):
            raise ValueError("Jumlah baris embedding tidak sama dengan jumlah doc_id.")
        if embeddings.shape[1] != metadata["dimension"]:
            raise ValueError("Dimensi embedding tidak cocok dengan metadata.")
        if not np.isfinite(embeddings).all():
            raise ValueError("Matriks embedding mengandung nilai non-finite.")
        norms = np.linalg.norm(embeddings, axis=1)
        if not np.allclose(norms, 1.0, rtol=1e-3, atol=1e-3):
            raise ValueError("Setiap embedding dokumen harus ternormalisasi L2.")

        model_name = metadata["model_name"]
        model_revision = metadata["model_revision"]
        max_length = metadata["max_length"]
        if not isinstance(model_name, str) or not model_name:
            raise ValueError("Nama model pada metadata tidak valid.")
        if not isinstance(model_revision, str) or not model_revision:
            raise ValueError("Revisi model pada metadata tidak valid.")
        if not isinstance(max_length, int) or max_length <= 0:
            raise ValueError("max_length pada metadata tidak valid.")

        return cls(embeddings, doc_ids, model_name, model_revision, max_length)

    def encode_query(self, query: str, encoder: SentenceEncoder) -> np.ndarray:
        """Encode and normalize one minimally cleaned query."""
        cleaned_query = clean_query_text(query)
        if not cleaned_query:
            raise ValueError("Query kosong setelah URL dan spasi dibersihkan.")

        encoder.max_seq_length = self.max_length
        query_embeddings = normalize_embeddings(
            encoder.encode(
                [cleaned_query],
                batch_size=1,
                normalize_embeddings=False,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        )
        if query_embeddings.shape != (1, self.embeddings.shape[1]):
            raise ValueError("Dimensi embedding query tidak cocok dengan indeks.")
        return query_embeddings[0]

    def score_all(self, query: str, encoder: SentenceEncoder) -> np.ndarray:
        """Return dense cosine scores for every indexed document."""
        query_embedding = self.encode_query(query, encoder)
        return np.asarray(self.embeddings @ query_embedding, dtype=np.float32)
