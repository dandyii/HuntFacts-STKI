import json
from pathlib import Path

import numpy as np
import pytest

from dense import (
    DenseIndex,
    clean_query_text,
    convex_fusion,
    min_max_normalize,
    normalize_embeddings,
    reciprocal_rank_fusion,
)


def _write_index(tmp_path: Path, doc_ids: list[int]) -> tuple[Path, Path]:
    embeddings_path = tmp_path / "dense.npy"
    metadata_path = tmp_path / "dense_meta.json"
    np.save(embeddings_path, normalize_embeddings(np.array([[3, 4], [4, 3]], dtype=np.float32)))
    metadata_path.write_text(
        json.dumps(
            {
                "model_name": "BAAI/bge-m3",
                "model_revision": "test-revision",
                "dimension": 2,
                "max_length": 512,
                "created_at": "2026-01-01T00:00:00+00:00",
                "doc_ids": doc_ids,
            }
        ),
        encoding="utf-8",
    )
    return embeddings_path, metadata_path


def test_min_max_normalize_handles_constant_scores():
    np.testing.assert_array_equal(min_max_normalize(np.array([2.0, 2.0])), [0.0, 0.0])
    np.testing.assert_allclose(min_max_normalize(np.array([1.0, 2.0, 3.0])), [0.0, 0.5, 1.0])


def test_convex_fusion_uses_min_max_scores_and_alpha():
    dense_scores = np.array([0.0, 10.0, 5.0])
    bm25_scores = np.array([4.0, 2.0, 3.0])

    result = convex_fusion(dense_scores, bm25_scores, alpha=0.25)

    np.testing.assert_allclose(result, [0.75, 0.25, 0.5])


def test_convex_fusion_rejects_mismatched_scores_and_invalid_alpha():
    with pytest.raises(ValueError, match="sama"):
        convex_fusion(np.array([1.0]), np.array([1.0, 2.0]), alpha=0.5)
    with pytest.raises(ValueError, match="Alpha"):
        convex_fusion(np.array([1.0]), np.array([1.0]), alpha=1.1)


def test_reciprocal_rank_fusion_uses_one_based_ranks_and_top_k():
    dense_scores = np.array([0.9, 0.8, 0.1])
    bm25_scores = np.array([0.1, 0.9, 0.2])

    result = reciprocal_rank_fusion(dense_scores, bm25_scores, top_k=2)

    np.testing.assert_allclose(
        result,
        [1 / 61, 1 / 62 + 1 / 61, 1 / 62],
    )


def test_embedding_normalization_returns_float32_unit_rows():
    embeddings = normalize_embeddings(np.array([[3.0, 4.0], [5.0, 12.0]]))

    assert embeddings.shape == (2, 2)
    assert embeddings.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), [1.0, 1.0])


def test_embedding_normalization_rejects_zero_rows():
    with pytest.raises(ValueError, match="norma L2 nol"):
        normalize_embeddings(np.array([[0.0, 0.0]], dtype=np.float32))


def test_dense_index_checks_doc_id_order(tmp_path):
    embeddings_path, metadata_path = _write_index(tmp_path, [12, 34])

    index = DenseIndex.load(embeddings_path, metadata_path, expected_doc_ids=[12, 34])

    assert index.doc_ids == (12, 34)
    with pytest.raises(ValueError, match="Urutan doc_id"):
        DenseIndex.load(embeddings_path, metadata_path, expected_doc_ids=[34, 12])


def test_dense_index_encodes_clean_query_and_scores_every_document(tmp_path):
    embeddings_path = tmp_path / "dense.npy"
    metadata_path = tmp_path / "dense_meta.json"
    np.save(embeddings_path, np.eye(2, dtype=np.float32))
    metadata_path.write_text(
        json.dumps(
            {
                "model_name": "BAAI/bge-m3",
                "model_revision": "test-revision",
                "dimension": 2,
                "max_length": 256,
                "created_at": "2026-01-01T00:00:00+00:00",
                "doc_ids": [1, 2],
            }
        ),
        encoding="utf-8",
    )

    class FakeEncoder:
        max_seq_length = 1

        def encode(self, sentences, **kwargs):
            assert sentences == ["Pesan klaim"]
            return np.array([[3.0, 4.0]], dtype=np.float32)

    index = DenseIndex.load(embeddings_path, metadata_path)
    scores = index.score_all("Pesan https://example.test/abc   klaim", FakeEncoder())

    assert scores.shape == (2,)
    np.testing.assert_allclose(scores, [0.6, 0.8])
    assert clean_query_text("  pesan   www.example.test/path  klaim ") == "pesan klaim"


@pytest.mark.slow
@pytest.mark.skipif(
    not (
        (Path(__file__).resolve().parents[1] / "artifacts" / "dense_bge_m3.npy").exists()
        and (Path(__file__).resolve().parents[1] / "artifacts" / "dense_meta.json").exists()
    ),
    reason="Indeks embedding BGE-M3 belum dibuat.",
)
def test_generated_dense_artifact_has_normalized_rows():
    root = Path(__file__).resolve().parents[1]
    index = DenseIndex.load(
        root / "artifacts" / "dense_bge_m3.npy",
        root / "artifacts" / "dense_meta.json",
    )

    assert index.embeddings.dtype == np.float32
    assert index.embeddings.shape == (len(index.doc_ids), 1024)
