"""Merge fc450 chunk shards (fc450_part0..3.sqlite) into main DB."""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, DB_PATH

COLS = ["chunk_id", "variant", "book_id", "chunk_index", "parent_id", "text", "embed_text", "lexical_text",
        "token_count", "char_count", "page_start", "page_end", "shamela_page_start", "shamela_page_end",
        "parts", "heading", "heading_path", "unit_type", "has_footnotes", "content_class", "pipeline_version"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="fc450")
    ap.add_argument("--parts", type=int, default=4)
    ap.add_argument("--keep-parts", action="store_true")
    args = ap.parse_args()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.execute("DELETE FROM chunks WHERE variant=?", (args.variant,))
    conn.commit()
    cols_sql = ",".join(COLS)
    for i in range(args.parts):
        p = DATA / f"{args.variant}_part{i}.sqlite"
        if not p.exists():
            print("missing", p); continue
        conn.execute("ATTACH DATABASE ? AS part", (str(p),))
        n = conn.execute("SELECT count(*) FROM part.chunks WHERE variant=?", (args.variant,)).fetchone()[0]
        conn.execute(f"INSERT OR REPLACE INTO main.chunks({cols_sql}) SELECT {cols_sql} FROM part.chunks WHERE variant=?", (args.variant,))
        conn.commit()
        conn.execute("DETACH DATABASE part")
        print(f"part{i}: merged {n}")
        if not args.keep_parts:
            p.unlink(missing_ok=True)
            Path(str(p) + "-wal").unlink(missing_ok=True)
            Path(str(p) + "-shm").unlink(missing_ok=True)
    total = conn.execute("SELECT count(*) FROM chunks WHERE variant=?", (args.variant,)).fetchone()[0]
    print("total", args.variant, total)
    conn.close()


if __name__ == "__main__":
    main()
