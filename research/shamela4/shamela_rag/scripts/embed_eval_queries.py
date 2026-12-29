"""Encode eval query texts with Mizan-Embeddings-0.1B (CPU/GPU) to JSON."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARTIFACTS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=str(ARTIFACTS / "eval_queries_v2.json"))
    ap.add_argument("--output", default=str(ARTIFACTS / "embeddings" / "eval_query_vectors_v2.json"))
    ap.add_argument("--model", default="ALJIACHI/Mizan-Embeddings-0.1B")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    import numpy as np
    from sentence_transformers import SentenceTransformer

    qs = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    model = SentenceTransformer(args.model, device=args.device)
    model.max_seq_length = 512
    vecs = model.encode([q["query_norm"] for q in qs], normalize_embeddings=True, convert_to_numpy=True)
    out = [{"query_id": q["query_id"], "query_norm": q["query_norm"], "vector": vecs[i].astype(float).tolist()} for i, q in enumerate(qs)]
    p = Path(args.output)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(out)} query vectors -> {p}")


if __name__ == "__main__":
    main()
