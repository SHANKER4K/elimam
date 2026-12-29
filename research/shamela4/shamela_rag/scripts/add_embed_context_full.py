"""Populate embedding_text for full approved variant (fc450) with heading/book context."""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import connect  # noqa: E402

EDITION_SUFFIX_RE = re.compile(r"\s+-\s+(?:ط|ت|ن)\s+.*$")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None)
    ap.add_argument("--variant", default="fc450")
    ap.add_argument("--budget", type=int, default=40)
    args = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("ALJIACHI/Mizan-Embeddings-0.1B")
    def enc_count(text: str) -> int:
        return len(tok(text, add_special_tokens=False, truncation=False)["input_ids"])
    def trim(text: str, max_tokens: int) -> str:
        ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
        if len(ids) <= max_tokens:
            return text.strip()
        return tok.decode(ids[:max_tokens], skip_special_tokens=True).strip()

    conn = connect(Path(args.db)) if args.db else connect()
    rows = conn.execute(
        """SELECT c.chunk_id, c.book_id, c.embed_text, c.heading_path, c.heading, c.token_count, b.title_ar
           FROM chunks c JOIN books b ON b.book_id=c.book_id WHERE c.variant=?""",
        (args.variant,),
    ).fetchall()
    print(f"{len(rows)} chunks to context-prefix", flush=True)
    cache: dict[tuple[int, str], tuple[str, int]] = {}
    batch = []
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        key = (r["book_id"], r["heading_path"] or r["heading"] or "")
        pre = cache.get(key)
        if pre is None:
            title = trim(EDITION_SUFFIX_RE.sub("", r["title_ar"]).strip(), 12)
            hp = r["heading_path"] or r["heading"] or ""
            parts = [p.strip() for p in hp.split(">") if p.strip()]
            leaf = " > ".join(parts[-2:]) if len(parts) >= 2 else (parts[0] if parts else "")
            ctx = f"{title} > {leaf}" if leaf and leaf != title else title
            prefix = trim(ctx, args.budget)
            pre = (prefix, enc_count(prefix))
            cache[key] = pre
        prefix, pc = pre
        emb_text = (prefix + "\n" + r["embed_text"]).strip()
        batch.append((emb_text, r["token_count"] + pc, r["chunk_id"]))
        if len(batch) >= 1000:
            conn.executemany("UPDATE chunks SET embedding_text=?, embedding_token_count=? WHERE chunk_id=?", batch)
            conn.commit(); batch = []
        if i % 100000 == 0:
            print(f"{i}/{len(rows)} ({time.time()-t0:.1f}s) prefixes={len(cache)}", flush=True)
    if batch:
        conn.executemany("UPDATE chunks SET embedding_text=?, embedding_token_count=? WHERE chunk_id=?", batch)
        conn.commit()
    print(f"done {len(rows)} rows, {len(cache)} prefixes, {time.time()-t0:.1f}s", flush=True)
    conn.close()


if __name__ == "__main__":
    main()
