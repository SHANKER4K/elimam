#!/usr/bin/env python3
"""Build the local `quran` Qdrant collection from exported Tanzil verses.

Source: data/quran_tanzil.jsonl.gz (ids, text, surah, surah_number, ayah_number),
exported from the old Quran collection. Vectors: Mizan-Embeddings-0.1B via the
local `/embed` service + Arabic BM25 (`Qdrant/bm25`, language=arabic).

Creates physical collection approved_quran_v1_blue and alias approved_quran_v1.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import uuid
from pathlib import Path

import requests
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import normalize_arabic  # noqa: E402

ROOT = HERE.parent
DEFAULT_SOURCE = ROOT / "data" / "quran_tanzil.jsonl.gz"
PHYSICAL = "approved_quran_v1_blue"
ALIAS = "approved_quran_v1"
NAMESPACE = uuid.UUID("2d1f15d9-3a1e-5f7c-9b0a-3f6c1e7a9d24")


def point_id(ids: str) -> str:
    return str(uuid.uuid5(NAMESPACE, f"shamela-rag/quran/v1/{ids}"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(DEFAULT_SOURCE))
    ap.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    ap.add_argument("--embedding-url", default="http://127.0.0.1:8082")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--cache-dir", default="/tmp/fastembed_cache")
    args = ap.parse_args()

    rows = []
    with gzip.open(args.source, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    print(f"loaded {len(rows)} verses", flush=True)

    client = QdrantClient(url=args.qdrant_url, timeout=120)
    if client.collection_exists(PHYSICAL):
        client.delete_collection(PHYSICAL)
    dense_kwargs = {"size": 768, "distance": models.Distance.COSINE, "on_disk": True}
    if "datatype" in getattr(models.VectorParams, "model_fields", {}):
        dense_kwargs["datatype"] = "float16"
    client.create_collection(
        PHYSICAL,
        vectors_config={"dense": models.VectorParams(**dense_kwargs)},
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(
                modifier=models.Modifier.IDF,
                index=models.SparseIndexParams(on_disk=True),
            )
        },
        on_disk_payload=True,
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128, on_disk=True),
        quantization_config=models.BinaryQuantization(
            binary=models.BinaryQuantizationConfig(always_ram=True)
        ),
    )
    for field, schema in {
        "ids": models.PayloadSchemaType.KEYWORD,
        "surah": models.PayloadSchemaType.KEYWORD,
        "surah_number": models.PayloadSchemaType.INTEGER,
        "ayah_number": models.PayloadSchemaType.INTEGER,
    }.items():
        client.create_payload_index(PHYSICAL, field, field_schema=schema, wait=True)

    sparse_model = SparseTextEmbedding(
        model_name="Qdrant/bm25", language="arabic", threads=args.threads, cache_dir=args.cache_dir
    )
    base = args.embedding_url.rstrip("/")
    t0 = time.time()
    B = args.batch_size
    for i in range(0, len(rows), B):
        batch = rows[i : i + B]
        texts = [normalize_arabic(r["text"]) for r in batch]
        resp = requests.post(base + "/embed", json={"inputs": texts}, timeout=120)
        resp.raise_for_status()
        dense = resp.json()
        sparse = list(sparse_model.embed(texts, batch_size=min(B, len(texts))))
        if len(dense) != len(batch) or len(sparse) != len(batch):
            raise RuntimeError(f"batch {i}: vector count mismatch")
        points = []
        for row, d, s in zip(batch, dense, sparse):
            points.append(
                models.PointStruct(
                    id=point_id(row["ids"]),
                    vector={
                        "dense": d,
                        "bm25": models.SparseVector(
                            indices=s.indices.tolist(), values=s.values.tolist()
                        ),
                    },
                    payload={
                        "collection": "quran",
                        "ids": row["ids"],
                        "text": row["text"],
                        "surah": row["surah"],
                        "surah_number": row["surah_number"],
                        "ayah_number": row["ayah_number"],
                    },
                )
            )
        client.upsert(PHYSICAL, points=points, wait=True)
        if (i // B) % 20 == 0 or i + B >= len(rows):
            print(
                f"upserted {min(i + B, len(rows))}/{len(rows)} "
                f"({(min(i + B, len(rows))) / max(time.time() - t0, 1e-9):.1f} quran pts/s)",
                flush=True,
            )

    client.update_collection_aliases(
        change_aliases_operations=[
            models.DeleteAliasOperation(
                delete_alias=models.DeleteAlias(alias_name=ALIAS)
            ),
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=PHYSICAL, alias_name=ALIAS
                )
            ),
        ]
    )
    info = client.get_collection(PHYSICAL)
    print(
        "done:",
        PHYSICAL,
        "points=",
        info.points_count,
        "status=",
        info.status,
        "alias=",
        ALIAS,
        "elapsed=",
        round(time.time() - t0, 1),
        "s",
    )


if __name__ == "__main__":
    main()
