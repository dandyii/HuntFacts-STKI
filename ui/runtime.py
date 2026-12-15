import os
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from dense import DenseIndex, MODEL_NAME, MODEL_REVISION, convex_fusion
from huntfacts_core import HuntFactsEngine


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_PATH = os.path.join(ROOT, "artifacts", "engine_full.pkl")
DOCS_PATH = os.path.join(ROOT, "artifacts", "docs_clean.csv")
EVAL_PATH = os.path.join(ROOT, "data", "eval")
DENSE_EMBEDDINGS_PATH = os.path.join(ROOT, "artifacts", "dense_bge_m3.npy")
DENSE_METADATA_PATH = os.path.join(ROOT, "artifacts", "dense_meta.json")
EXAMPLES = [
    "Pesan berantai menyebut air rebusan tanaman tertentu bisa menyembuhkan semua penyakit.",
    "Ada kabar bantuan tunai baru yang meminta warga mengisi formulir melalui sebuah tautan.",
    "Pesan menyebut sebuah produk rumah tangga dapat mencegah penularan penyakit.",
]


def _console_error(context: str, exc: Exception) -> None:
    print(
        f"[HuntFacts] {context}: {type(exc).__name__}: {exc}",
        file=sys.stderr,
    )


@st.cache_resource(show_spinner="Memuat indeks klarifikasi, mohon tunggu sebentar...")
def _load_engine():
    if os.path.exists(ENGINE_PATH):
        return HuntFactsEngine.load(ENGINE_PATH)
    docs = pd.read_csv(DOCS_PATH).fillna("")
    return HuntFactsEngine.from_docs(docs, chain_stop=True, slang_norm=True)


def load_engine() -> HuntFactsEngine | None:
    try:
        return _load_engine()
    except Exception as exc:
        _console_error("Pemuatan indeks gagal", exc)
        st.error(
            "Indeks klarifikasi belum dapat dimuat. "
            "Silakan muat ulang halaman atau coba lagi nanti."
        )
        return None


def load_evaluation_file(name: str) -> pd.DataFrame | None:
    path = os.path.join(EVAL_PATH, name)
    if not os.path.exists(path):
        return None
    return pd.read_csv(path).fillna("")


def validate_query(query: str) -> str | None:
    if not query.strip():
        return "Tempel dulu pesan yang ingin dicari."
    if len(query) > 5000:
        return "Pesan terlalu panjang. Maksimal 5.000 karakter. Persingkat lalu coba lagi."
    return None


@st.cache_resource
def _load_dense_index(expected_doc_ids: tuple[int, ...]) -> DenseIndex:
    return DenseIndex.load(
        DENSE_EMBEDDINGS_PATH,
        DENSE_METADATA_PATH,
        expected_doc_ids=expected_doc_ids,
    )


@st.cache_resource
def _load_dense_encoder() -> Any:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(
        MODEL_NAME,
        revision=MODEL_REVISION,
        device=device,
    )


def load_dense_runtime(engine: HuntFactsEngine) -> tuple[DenseIndex, Any] | None:
    try:
        expected_doc_ids = tuple(int(value) for value in engine.docs["doc_id"])
        dense_index = _load_dense_index(expected_doc_ids)
        encoder = _load_dense_encoder()
        return dense_index, encoder
    except Exception as exc:
        _console_error("Pemuatan dense gagal", exc)
        return None


@dataclass
class SearchOutcome:
    terms: list[str]
    rows: list[dict[str, Any]]
    notice: str | None = None
    error: str | None = None


def _hybrid_search(
    engine: HuntFactsEngine,
    dense_index: DenseIndex,
    encoder: Any,
    query: str,
    top_k: int,
    weights: tuple[float, float],
    reduce_k: int | None,
) -> tuple[list[str], list[dict[str, Any]]]:
    terms = engine.query_terms(query, reduce_k)
    bm25_scores = engine.score(terms, method="bm25", weights=weights)
    dense_scores = dense_index.score_all(query, encoder)
    fused_scores = convex_fusion(dense_scores, bm25_scores, alpha=0.5)
    order = np.argsort(-fused_scores, kind="stable")[:top_k]
    order = order[fused_scores[order] > 0]

    rows = []
    for index, score in zip(order, fused_scores[order]):
        doc = engine.docs.iloc[index]
        rows.append(
            {
                "doc_id": int(doc["doc_id"]),
                "title": doc["title"],
                "score": float(score),
                "link": doc["link"],
                "title_html": engine.highlight(doc["title"], terms),
                "snippet_html": engine.highlight(
                    doc["content_display"],
                    terms,
                    snippet_words=45,
                ),
            }
        )
    return terms, rows


def search_with_fallback(
    engine: HuntFactsEngine,
    query: str,
    *,
    method: str,
    top_k: int,
    weights: tuple[float, float],
    reduce_k: int | None,
) -> SearchOutcome:
    if method == "hybrid":
        try:
            dense_runtime = load_dense_runtime(engine)
            if dense_runtime is None:
                raise RuntimeError("Runtime dense tidak tersedia.")
            dense_index, encoder = dense_runtime
            terms, rows = _hybrid_search(
                engine,
                dense_index,
                encoder,
                query,
                top_k,
                weights,
                reduce_k,
            )
            return SearchOutcome(terms=terms, rows=rows)
        except Exception as exc:
            _console_error("Pencarian hybrid gagal", exc)

        try:
            terms, rows = engine.search(
                query,
                method="bm25",
                top_k=top_k,
                weights=weights,
                reduce_k=reduce_k,
            )
            return SearchOutcome(
                terms=terms,
                rows=rows,
                notice="Mode hybrid belum tersedia. Pencarian dilanjutkan memakai BM25.",
            )
        except Exception as exc:
            _console_error("Pencarian BM25 cadangan gagal", exc)
            return SearchOutcome(
                terms=[],
                rows=[],
                error="Pencarian belum dapat dilakukan. Silakan coba lagi.",
            )

    try:
        terms, rows = engine.search(
            query,
            method=method,
            top_k=top_k,
            weights=weights,
            reduce_k=reduce_k,
        )
        return SearchOutcome(terms=terms, rows=rows)
    except Exception as exc:
        _console_error("Pencarian gagal", exc)
        return SearchOutcome(
            terms=[],
            rows=[],
            error="Pencarian belum dapat dilakukan. Silakan coba lagi.",
        )
