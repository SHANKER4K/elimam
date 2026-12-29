"""Add heading/book context prefix to embedding text (stored in chunks.embedding_text).

Body-only text stays in embed_text/lexical_text (used for gold matching and BM25).
embedding_text = compact context (book title + heading leaf/path) + newline + embed_text.
Prefix budgets keep prefix + chunk safely below 512 (c450v2) / 1024 (c850v2).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import connect  # noqa: E402

BUDGETS = {"c450v2": 40, "c850v2": 80}
EDITION_SUFFIX_RE = re.compile(r"\s+-\s+(?:ط|ت|ن)\s+.*$")


def clean_title(title: str) -> str:
    return EDITION_SUFFIX_RE.sub("", title).strip()


def main() -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("ALJIACHI/Mizan-Embeddings-0.1B")

    def enc(text: str) -> list[int]:
        return tok(text, add_special_tokens=False, truncation=False)["input_ids"]

    def trim(text: str, max_tokens: int) -> str:
        ids = enc(text)
        if len(ids) <= max_tokens:
            return text.strip()
        return tok.decode(ids[:max_tokens], skip_special_tokens=True).strip()

    conn = connect()
    cols = {r[1] for r in conn.execute("PRAGMA table_info(chunks)")}
    if "embedding_text" not in cols:
        conn.execute("ALTER TABLE chunks ADD COLUMN embedding_text TEXT")
    if "embedding_token_count" not in cols:
        conn.execute("ALTER TABLE chunks ADD COLUMN embedding_token_count INTEGER")

    for variant, budget in BUDGETS.items():
        rows = conn.execute(
            """SELECT c.chunk_id, c.book_id, c.embed_text, c.heading_path, c.heading, c.token_count, b.title_ar
               FROM chunks c JOIN books b ON b.book_id=c.book_id WHERE c.variant=?""",
            (variant,),
        ).fetchall()
        cache: dict[tuple[int, str], str] = {}
        for r in rows:
            key = (r["book_id"], r["heading_path"] or r["heading"] or "")
            prefix = cache.get(key)
            if prefix is None:
                title = trim(clean_title(r["title_ar"]), 12)
                hp = r["heading_path"] or r["heading"] or ""
                parts = [p.strip() for p in hp.split(">") if p.strip()]
                leaf = " > ".join(parts[-2:]) if len(parts) >= 2 else (parts[0] if parts else "")
                ctx = f"{title} > {leaf}" if leaf and leaf != title else title
                prefix = trim(ctx, budget)
                cache[key] = prefix
            emb_text = (prefix + "\n" + r["embed_text"]).strip()
            pcount = len(enc(prefix))
            conn.execute(
                "UPDATE chunks SET embedding_text=?, embedding_token_count=? WHERE chunk_id=?",
                (emb_text, r["token_count"] + pcount, r["chunk_id"]),
            )
        conn.commit()
        print(f"{variant}: updated {len(rows)} rows, {len(cache)} distinct prefixes")
    conn.close()


if __name__ == "__main__":
    main()
