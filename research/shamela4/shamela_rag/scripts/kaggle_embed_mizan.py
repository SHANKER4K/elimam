"""Embed pilot chunks with Mizan-Embeddings-0.1B on Kaggle / GPU.

Input : gzipped JSONL with chunk_id, book_id, token_count, embed_text
Output: Parquet shard with chunk_id + fp16 embedding bytes (dim=768).

Two T4 GPUs: run two processes, one per GPU and shard:
  CUDA_VISIBLE_DEVICES=0 python kaggle_embed_mizan.py --input pilot_c450.jsonl.gz --output c450_shard0.parquet --chunk-variant c450 --max-seq-length 512 --shard-index 0 --num-shards 2
  CUDA_VISIBLE_DEVICES=1 python kaggle_embed_mizan.py --input pilot_c450.jsonl.gz --output c450_shard1.parquet --chunk-variant c450 --max-seq-length 512 --shard-index 1 --num-shards 2
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from sentence_transformers import SentenceTransformer

SCHEMA = pa.schema([
    ("chunk_id", pa.string()),
    ("book_id", pa.int32()),
    ("token_count", pa.int32()),
    ("chunk_variant", pa.string()),
    ("embedding", pa.binary()),
    ("dim", pa.int16()),
    ("model", pa.string()),
    ("max_seq_length", pa.int16()),
])


def select_shard(chunk_id: str, index: int, num_shards: int) -> bool:
    if num_shards <= 1:
        return True
    h = int(hashlib.md5(chunk_id.encode("utf-8")).hexdigest(), 16)
    return h % num_shards == index


def iter_rows(path: Path, shard_index: int, num_shards: int):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if select_shard(row["chunk_id"], shard_index, num_shards):
                yield row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--chunk-variant", required=True, choices=["c450", "c850", "c450v2", "c850v2", "fc450"])
    ap.add_argument("--model", default="ALJIACHI/Mizan-Embeddings-0.1B")
    ap.add_argument("--max-seq-length", type=int, required=True, choices=[512, 1024])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if device.startswith("cuda") and not use_cuda:
        raise SystemExit("CUDA requested but not available")
    print(f"device={device} gpu={torch.cuda.get_device_name(0) if use_cuda else 'cpu'} max_seq={args.max_seq_length}", flush=True)

    model_kwargs = {"torch_dtype": torch.float16} if use_cuda else {}
    t0 = time.time()
    model = SentenceTransformer(args.model, device=device, model_kwargs=model_kwargs)
    model.max_seq_length = args.max_seq_length
    dim = model.get_embedding_dimension() if hasattr(model, "get_embedding_dimension") else model.get_sentence_embedding_dimension()
    print(f"model loaded in {time.time()-t0:.1f}s dim={dim}", flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows_iter = iter_rows(Path(args.input), args.shard_index, args.num_shards)
    writer = pq.ParquetWriter(out_path, SCHEMA)
    buf: list[dict] = []
    n_done = 0
    t0 = time.time()

    def flush() -> None:
        nonlocal buf, n_done
        if not buf:
            return
        texts = [r["embed_text"] for r in buf]
        emb = model.encode(
            texts,
            batch_size=args.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        emb16 = emb.astype(np.float16)
        table = pa.table({
            "chunk_id": [r["chunk_id"] for r in buf],
            "book_id": pa.array([r["book_id"] for r in buf], type=pa.int32()),
            "token_count": pa.array([r["token_count"] for r in buf], type=pa.int32()),
            "chunk_variant": [args.chunk_variant] * len(buf),
            "embedding": [e.tobytes() for e in emb16],
            "dim": pa.array([emb16.shape[1]] * len(buf), type=pa.int16()),
            "model": [args.model] * len(buf),
            "max_seq_length": pa.array([args.max_seq_length] * len(buf), type=pa.int16()),
        }, schema=SCHEMA)
        writer.write_table(table)
        n_done += len(buf)
        elapsed = time.time() - t0
        print(f"wrote {n_done} rows ({len(buf)} this batch), {n_done/max(elapsed,1e-9):.2f} chunks/s", flush=True)
        buf = []

    for row in rows_iter:
        buf.append(row)
        if args.limit and n_done + len(buf) >= args.limit:
            break
        if len(buf) >= 2048:
            flush()
    flush()
    writer.close()
    manifest = {
        "input": str(args.input), "output": str(out_path), "rows": n_done,
        "chunk_variant": args.chunk_variant, "model": args.model,
        "max_seq_length": args.max_seq_length, "batch_size": args.batch_size,
        "shard_index": args.shard_index, "num_shards": args.num_shards,
        "elapsed_sec": round(time.time() - t0, 2),
        "chunks_per_sec": round(n_done / max(time.time() - t0, 1e-9), 2),
    }
    out_path.with_suffix(out_path.suffix + ".manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
