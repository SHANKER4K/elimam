"""Evaluate pilot dense / sparse / hybrid retrieval in local Qdrant.

Run with the qdrant-env Python (qdrant-client, fastembed, pyarrow, numpy).
Query dense vectors are precomputed by embed_eval_queries.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARTIFACTS, DB_PATH, connect, normalize_arabic  # noqa: E402

# Gold is defined per query in eval_queries_v2.json: expected_book_ids + gold_terms.


def load_vectors(path: Path) -> dict[str, np.ndarray]:
    t = pq.read_table(path)
    ids = t.column("chunk_id").to_pylist()
    dims = t.column("dim").to_pylist()
    embs = t.column("embedding").to_pylist()
    out = {}
    for cid, dim, raw in zip(ids, dims, embs):
        v = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        assert len(v) == dim == 768
        out[cid] = v
    return out


def build_gold(conn, variant: str, queries: list[dict]) -> tuple[dict[str, set[str]], dict[str, str]]:
    gold: dict[str, set[str]] = {}
    source: dict[str, str] = {}
    for q in queries:
        qid = q["query_id"]
        bids = q.get("expected_book_ids") or [q.get("expected_book_id")]
        bids = [int(b) for b in bids if b is not None]
        terms = [normalize_arabic(t) for t in (q.get("gold_terms") or [])]
        ids: set[str] = set()
        for b in bids:
            for term in terms:
                rows = conn.execute(
                    "SELECT chunk_id FROM chunks WHERE variant=? AND book_id=? AND (embed_text LIKE ? OR heading LIKE ?)",
                    (variant, b, f"%{term}%", f"%{term}%"),
                ).fetchall()
                ids |= {r["chunk_id"] for r in rows}
        src = "term"
        if not ids:
            for b in bids:
                page = q.get("expected_page")
                if page is None:
                    continue
                rows = conn.execute(
                    "SELECT chunk_id FROM chunks WHERE variant=? AND book_id=? AND page_start<=? AND page_end>=?",
                    (variant, b, page, page),
                ).fetchall()
                ids |= {r["chunk_id"] for r in rows}
            src = "page_fallback"
        gold[qid] = ids
        source[qid] = f"{src}:{len(ids)}"
    return gold, source

def evaluate(client: QdrantClient, coll: str, queries: list[dict], qvecs: dict[str, np.ndarray], gold: dict[str, set[str]],
             sparse_model: SparseTextEmbedding, expected_books: dict[str, set[int]]) -> tuple[dict, dict]:
    modes = ["dense", "sparse", "hybrid"]
    per_query: dict[str, dict] = {}
    agg = {m: {"hit@1": 0.0, "hit@5": 0.0, "hit@10": 0.0, "mrr": 0.0, "book_hit@1": 0.0, "book_hit@10": 0.0} for m in modes}

    def hit_metrics(cids: list[str], qid: str) -> dict:
        g = gold[qid]
        hit1 = bool(cids[:1] and cids[0] in g)
        hit5 = any(c in g for c in cids[:5])
        hit10 = any(c in g for c in cids[:10])
        rr = 0.0
        for i, c in enumerate(cids[:10], 1):
            if c in g:
                rr = 1.0 / i
                break
        return {"hit@1": hit1, "hit@5": hit5, "hit@10": hit10, "mrr": rr}

    for q in queries:
        qid = q["query_id"]
        qv = qvecs[qid]
        qsparse_emb = next(iter(sparse_model.query_embed([q["query_norm"]])))
        qsparse = models.SparseVector(indices=qsparse_emb.indices.tolist(), values=qsparse_emb.values.tolist())
        hits_by_mode = {}
        for mode in modes:
            t0 = time.time()
            if mode == "dense":
                res = client.query_points(coll, query=qv, using="dense", limit=10, with_payload=True)
            elif mode == "sparse":
                res = client.query_points(coll, query=qsparse, using="bm25", limit=10, with_payload=True)
            else:
                res = client.query_points(
                    coll,
                    prefetch=[
                        models.Prefetch(query=qv, using="dense", limit=100),
                        models.Prefetch(query=qsparse, using="bm25", limit=100),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=10,
                    with_payload=True,
                )
            latency = (time.time() - t0) * 1000
            pts = res.points
            cids = [p.payload["chunk_id"] for p in pts]
            books = [p.payload["book_id"] for p in pts]
            hm = hit_metrics(cids, qid)
            eb = expected_books[qid]
            hm["book_hit@1"] = bool(books[:1] and books[0] in eb)
            hm["book_hit@10"] = any(b in eb for b in books[:10])
            for k in agg[mode]:
                agg[mode][k] += float(hm[k])
            hits_by_mode[mode] = {"top": cids, "scores": [round(float(p.score), 5) for p in pts],
                                  "metrics": hm, "latency_ms": round(latency, 1),
                                  "top_books": books}
        per_query[qid] = {"expected_book_ids": sorted(expected_books[qid]), "gold": sorted(gold[qid]), "modes": hits_by_mode}

    n = len(queries)
    summary = {m: {k: round(v / n, 4) for k, v in d.items()} for m, d in agg.items()}
    return summary, per_query


def run_variant(variant: str, parquet: Path, queries: list[dict], qvecs: dict[str, np.ndarray], output_dir: Path, tag: str = "v2") -> dict:
    conn = connect()
    rows = [dict(r) for r in conn.execute(
        "SELECT chunk_id, book_id, page_start, page_end, token_count, embed_text FROM chunks WHERE variant=? ORDER BY book_id, chunk_index",
        (variant,),
    )]
    vecs = load_vectors(parquet)
    missing = [r["chunk_id"] for r in rows if r["chunk_id"] not in vecs]
    extra = [cid for cid in vecs if cid not in {r["chunk_id"] for r in rows}]
    assert not missing and not extra, f"vector/chunk mismatch missing={len(missing)} extra={len(extra)}"
    print(f"{variant}: {len(rows)} chunks, vectors matched", flush=True)

    gold, gold_src = build_gold(conn, variant, queries)
    print(f"{variant}: gold sizes {gold_src}", flush=True)

    sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25", language="arabic", threads=4)
    client = QdrantClient(":memory:")
    coll = f"pilot_{variant}"
    client.create_collection(
        collection_name=coll,
        vectors_config={"dense": models.VectorParams(size=768, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )

    t0 = time.time()
    texts = [r["embed_text"] for r in rows]
    # Sparse embeddings in batches, then upsert
    sparse_embs = list(sparse_model.embed(texts, batch_size=256))
    print(f"{variant}: BM25 sparse embeddings for {len(sparse_embs)} docs in {time.time()-t0:.1f}s (dim {len(sparse_embs[0].indices)})", flush=True)
    assert len(sparse_embs) == len(rows)

    B = 256
    for i in range(0, len(rows), B):
        pts = []
        for j, (r, se) in enumerate(zip(rows[i:i+B], sparse_embs[i:i+B])):
            pts.append(models.PointStruct(
                id=i + j,
                vector={"dense": vecs[r["chunk_id"]].tolist(),
                        "bm25": models.SparseVector(indices=se.indices.tolist(), values=se.values.tolist())},
                payload={"chunk_id": r["chunk_id"], "book_id": r["book_id"], "page_start": r["page_start"], "page_end": r["page_end"]},
            ))
        client.upsert(collection_name=coll, points=pts, wait=True)
    print(f"{variant}: upserted {len(rows)} points in {time.time()-t0:.1f}s", flush=True)

    expected_books = {q["query_id"]: set(int(b) for b in (q.get("expected_book_ids") or [q.get("expected_book_id")])) for q in queries}
    summary, per_query = evaluate(client, coll, queries, qvecs, gold, sparse_model, expected_books)
    out = {"variant": variant, "n_chunks": len(rows), "n_queries": len(queries), "gold_source": gold_src,
           "summary": summary, "per_query": per_query, "elapsed_sec": round(time.time() - t0, 1), "tag": tag}
    output_dir.mkdir(parents=True, exist_ok=True)
    # caller-specific suffix is set via global-ish attribute on run_variant call; keep filename in out['tag']
    (output_dir / f"eval_{variant}_{out.get('tag','v2')}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"variant": variant, "summary": summary}, ensure_ascii=False, indent=2), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="c450,c850")
    ap.add_argument("--queries", default=str(ARTIFACTS / "eval_queries_v2.json"))
    ap.add_argument("--qvecs", default=str(ARTIFACTS / "embeddings" / "eval_query_vectors_v2.json"))
    ap.add_argument("--suffix", default="v2")
    args = ap.parse_args()
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    qvec_data = json.loads(Path(args.qvecs).read_text(encoding="utf-8"))
    qvecs = {x["query_id"]: np.array(x["vector"], dtype=np.float32) for x in qvec_data}
    out_dir = ARTIFACTS / "eval"
    all_summary = {}
    for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
        parquet = ARTIFACTS / "embeddings" / f"pilot_{variant}.parquet"
        res = run_variant(variant, parquet, queries, qvecs, out_dir, tag=args.suffix)
        all_summary[variant] = res["summary"]
    (out_dir / f"summary_{args.suffix}.json").write_text(json.dumps(all_summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
