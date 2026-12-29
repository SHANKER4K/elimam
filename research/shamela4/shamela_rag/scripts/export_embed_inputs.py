"""Export pilot embedding inputs as gzipped JSONL, one file per variant."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARTIFACTS, connect


def main() -> None:
    out_dir = ARTIFACTS / "embed_inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = connect()
    for variant in ("c450v2", "c850v2"):
        path = out_dir / f"pilot_{variant}_ctx.jsonl.gz"
        n = 0
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
            rows = conn.execute(
                "SELECT chunk_id, book_id, COALESCE(embedding_token_count, token_count) AS token_count, COALESCE(embedding_text, embed_text) AS embed_text FROM chunks WHERE variant=? ORDER BY book_id, chunk_index",
                (variant,),
            )
            for r in rows:
                f.write(json.dumps({
                    "chunk_id": r["chunk_id"], "book_id": r["book_id"],
                    "token_count": r["token_count"], "embed_text": r["embed_text"],
                }, ensure_ascii=False) + "\n")
                n += 1
        print(f"{variant}: {n} rows -> {path} ({path.stat().st_size/1e6:.2f} MB)")
    conn.close()


if __name__ == "__main__":
    main()
