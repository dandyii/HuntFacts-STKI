"""Build the local BGE-M3 dense index from docs_clean.csv."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dense import (  # noqa: E402
    DEFAULT_MAX_LENGTH,
    MODEL_NAME,
    MODEL_REVISION,
    SentenceEncoder,
    normalize_embeddings,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bangun indeks embedding BGE-M3 lokal untuk HuntFacts."
    )
    parser.add_argument(
        "--docs",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "docs_clean.csv",
        help="Lokasi koleksi dokumen bersih.",
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "dense_bge_m3.npy",
        help="Lokasi keluaran matriks embedding float32.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "dense_meta.json",
        help="Lokasi keluaran metadata JSON.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Jumlah teks per batch encoding.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        choices=(256, 512),
        default=DEFAULT_MAX_LENGTH,
        help="Batas token dokumen dan query.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Perangkat encoding. auto memakai CUDA bila tersedia.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Gunakan bobot FP16 saat encoding. Memerlukan CUDA.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Izinkan penimpaan berkas embedding atau metadata yang sudah ada.",
    )
    return parser.parse_args()


def _load_encoder(
    device_option: str,
    use_fp16: bool,
    max_length: int,
) -> tuple[SentenceEncoder, str]:
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "Dependensi belum tersedia. Pasang PyTorch dan sentence-transformers "
            "sesuai requirements proyek."
        ) from exc

    device = device_option
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if use_fp16 and device != "cuda":
        raise SystemExit("--fp16 hanya dapat digunakan dengan --device cuda.")

    model: SentenceEncoder = SentenceTransformer(
        MODEL_NAME,
        revision=MODEL_REVISION,
        device=device,
    )
    model.max_seq_length = max_length
    if use_fp16:
        model.half()
    return model, device


def build_index(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise SystemExit("--batch-size harus lebih besar dari nol.")
    if args.embeddings.resolve() == args.metadata.resolve():
        raise SystemExit("Lokasi embedding dan metadata harus berbeda.")

    existing = [path for path in (args.embeddings, args.metadata) if path.exists()]
    if existing and not args.force:
        paths = ", ".join(str(path) for path in existing)
        raise SystemExit(
            f"Berkas keluaran sudah ada: {paths}. Gunakan --force untuk menimpa."
        )

    required_columns = {"doc_id", "title", "content_display"}
    docs = pd.read_csv(args.docs).fillna("")
    missing_columns = required_columns.difference(docs.columns)
    if missing_columns:
        raise ValueError(f"Kolom koleksi tidak lengkap: {sorted(missing_columns)}.")
    if docs.empty:
        raise ValueError("Koleksi dokumen kosong.")
    if docs["doc_id"].duplicated().any():
        raise ValueError("Kolom doc_id mengandung duplikat.")

    doc_ids = [int(value) for value in docs["doc_id"]]
    texts = [
        f"{title}\n{content}"
        for title, content in zip(
            docs["title"].astype(str),
            docs["content_display"].astype(str),
        )
    ]

    model_started = perf_counter()
    model, device = _load_encoder(args.device, args.fp16, args.max_length)
    model_load_seconds = perf_counter() - model_started
    encoding_started = perf_counter()
    raw_embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    embedding_generation_seconds = perf_counter() - encoding_started
    embeddings = normalize_embeddings(raw_embeddings)
    if embeddings.shape[0] != len(doc_ids):
        raise ValueError("Jumlah embedding hasil encoding tidak cocok dengan jumlah dokumen.")

    metadata = {
        "model_name": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "dimension": int(embeddings.shape[1]),
        "max_length": args.max_length,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "doc_ids": doc_ids,
        "batch_size": args.batch_size,
        "device": device,
        "precision": "float16" if args.fp16 else "float32",
        "document_text": "title + content_display, tanpa stemming dan stopword removal",
        "model_load_seconds": model_load_seconds,
        "embedding_generation_seconds": embedding_generation_seconds,
    }

    args.embeddings.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    embeddings_tmp = Path(f"{args.embeddings}.tmp")
    metadata_tmp = Path(f"{args.metadata}.tmp")
    try:
        with embeddings_tmp.open("wb") as file:
            np.save(file, embeddings, allow_pickle=False)
        metadata_tmp.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(embeddings_tmp, args.embeddings)
        os.replace(metadata_tmp, args.metadata)
    finally:
        embeddings_tmp.unlink(missing_ok=True)
        metadata_tmp.unlink(missing_ok=True)

    print(f"Indeks tersimpan: {args.embeddings}")
    print(f"Metadata tersimpan: {args.metadata}")
    print(f"Dokumen: {len(doc_ids)}, dimensi: {embeddings.shape[1]}, perangkat: {device}")


if __name__ == "__main__":
    build_index(_parse_args())
