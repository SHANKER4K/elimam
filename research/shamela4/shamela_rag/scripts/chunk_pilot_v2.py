"""Chunker v2 (pilot): improved streaming merge and tiny-chunk cleanup.

Differences from v1:
  - Small buffer before a large TOC section is combined with the leading items
    of that section instead of being emitted as a tiny standalone chunk.
  - Last partial chunk of a long section is carried forward and may merge with
    the next section.
  - Post-pass merges chunks < 60 tokens into a neighbor when the sum stays
    within the variant max tokens.
  - Emitted chunk gets the heading/path of the dominant section by token weight.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DB_PATH, PILOT, clean_markup, connect, normalize_arabic  # noqa: E402
from chunk_pilot import TokenCounter, build_sections, make_items  # noqa: E402

VARIANTS = {
    "c450v2": {"max_tokens": 450, "overlap_tokens": 60},
    "c850v2": {"max_tokens": 850, "overlap_tokens": 100},
}
MIN_MERGE = 60
PIPELINE_VERSION = "pilot_chunk_v2"


def merge_two(a: dict, b: dict, max_tokens: int) -> dict | None:
    """Merge adjacent chunks a then b if within max_tokens."""
    if a["token_count"] + b["token_count"] > max_tokens:
        return None
    parts = []
    for p in (a.get("parts") or "").split(",") + (b.get("parts") or "").split(","):
        if p and p not in parts:
            parts.append(p)
    return {
        "text": a["text"] + "\n" + b["text"],
        "embed_text": a["embed_text"] + " " + b["embed_text"],
        "lexical_text": a["lexical_text"] + " " + b["lexical_text"],
        "token_count": a["token_count"] + b["token_count"],
        "char_count": len(a["text"]) + 1 + len(b["text"]),
        "page_start": a["page_start"], "page_end": b["page_end"],
        "shamela_page_start": a["shamela_page_start"], "shamela_page_end": b["shamela_page_end"],
        "parts": ",".join(parts) if parts else None,
        "heading": a["heading"], "heading_path": a["heading_path"], "parent_id": a["parent_id"],
        "has_footnotes": 1 if (a["has_footnotes"] or b["has_footnotes"]) else 0,
    }


def cleanup_tiny(chunks: list[dict], book_id: int, variant: str, max_tokens: int) -> list[dict]:
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(chunks):
            c = chunks[i]
            if c["token_count"] >= MIN_MERGE:
                i += 1
                continue
            if i > 0:
                m = merge_two(chunks[i - 1], c, max_tokens)
                if m is not None:
                    chunks[i - 1].update(m)
                    del chunks[i]
                    changed = True
                    i = max(0, i - 1)
                    continue
            if i + 1 < len(chunks):
                m = merge_two(c, chunks[i + 1], max_tokens)
                if m is not None:
                    # keep the next chunk's identity/heading, prepend c's text
                    merged = dict(chunks[i + 1])
                    merged.update(m)
                    chunks[i + 1] = merged
                    del chunks[i]
                    changed = True
                    continue
            i += 1
    for idx, c in enumerate(chunks):
        c["chunk_index"] = idx
        c["chunk_id"] = f"{book_id}:{variant}:{idx:05d}"
    return chunks


def chunk_book_v2(book: dict, counter: TokenCounter, variants: dict) -> dict:
    pages_raw = [json.loads(l) for l in open(PILOT / str(book["book_id"]) / "pages.jsonl", encoding="utf-8")]
    pages_raw.sort(key=lambda p: p["shamela_page_id"])
    toc = [json.loads(l) for l in open(PILOT / str(book["book_id"]) / "toc.jsonl", encoding="utf-8")]

    pages = []
    page_items = []
    page_has_fn = []
    for p in pages_raw:
        body = clean_markup(p.get("body") or "")
        foot = clean_markup(p.get("footnotes") or "")
        text = body + ("\n" + foot if foot else "")
        pages.append(p)
        page_items.append(make_items(text, counter))
        page_has_fn.append(1 if foot else 0)

    sections = build_sections(toc, pages, book["title_ar"])
    sec_token_total = [0] * len(sections)
    all_chunks: dict[str, list[dict]] = {}
    all_parents: dict[str, dict] = {}

    for variant, cfg in variants.items():
        max_tokens = cfg["max_tokens"]
        overlap_tokens = cfg["overlap_tokens"]
        chunks: list[dict] = []
        cur: list[dict] = []
        cur_tokens = 0

        def emit(items: list[dict], secs: list[dict]) -> None:
            if not items:
                return
            weights: dict[int, int] = defaultdict(int)
            for it in items:
                weights[it["sec_idx"]] += it["nt"]
            dom_idx = max(weights, key=weights.get)
            sec = secs[dom_idx]
            idx = len(chunks)
            p_first = pages[items[0]["page_idx"]]
            p_last = pages[items[-1]["page_idx"]]
            parts = []
            for it in items:
                pv = pages[it["page_idx"]].get("part")
                if pv is not None and str(pv) not in parts:
                    parts.append(str(pv))
            original = "\n".join(it["orig"] for it in items)
            norm = " ".join(it["norm"] for it in items)
            chunks.append({
                "chunk_id": f"{book['book_id']}:{variant}:{idx:05d}",
                "variant": variant, "book_id": book["book_id"], "chunk_index": idx,
                "parent_id": f"{book['book_id']}:{variant}:sec:{dom_idx}",
                "text": original, "embed_text": norm, "lexical_text": norm,
                "token_count": sum(it["nt"] for it in items), "char_count": len(original),
                "page_start": p_first.get("page_num"), "page_end": p_last.get("page_num"),
                "shamela_page_start": p_first.get("shamela_page_id"),
                "shamela_page_end": p_last.get("shamela_page_id"),
                "parts": ",".join(parts) if parts else None,
                "heading": sec["heading"], "heading_path": sec["heading_path"],
                "unit_type": "section",
                "has_footnotes": 1 if any(page_has_fn[it["page_idx"]] for it in items) else 0,
            })

        for sec in sections:
            items = []
            for pi in range(sec["start"], sec["end"] + 1):
                for it in page_items[pi]:
                    items.append({**it, "page_idx": pi, "sec_idx": sec["sec_idx"]})
            sec_token_total[sec["sec_idx"]] = sum(it["nt"] for it in items)
            if not items:
                continue
            total = sec_token_total[sec["sec_idx"]]
            if total <= max_tokens:
                if cur and cur_tokens + total > max_tokens:
                    emit(cur, sections)
                    cur, cur_tokens = [], 0
                cur.extend(items)
                cur_tokens += total
            else:
                pos = 0
                if cur:
                    while pos < len(items) and cur_tokens + items[pos]["nt"] <= max_tokens:
                        cur.append(items[pos])
                        cur_tokens += items[pos]["nt"]
                        pos += 1
                    emit(cur, sections)
                    cur, cur_tokens = [], 0
                buf: list[dict] = []
                buf_tokens = 0
                for it in items[pos:]:
                    if buf and buf_tokens + it["nt"] > max_tokens:
                        emit(buf, sections)
                        tail: list[dict] = []
                        tail_tokens = 0
                        for prev in reversed(buf):
                            if tail_tokens + prev["nt"] <= overlap_tokens:
                                tail.insert(0, prev)
                                tail_tokens += prev["nt"]
                            else:
                                break
                        while tail and tail_tokens + it["nt"] > max_tokens:
                            rem = tail.pop(0)
                            tail_tokens -= rem["nt"]
                        buf, buf_tokens = tail, tail_tokens
                    buf.append(it)
                    buf_tokens += it["nt"]
                cur, cur_tokens = buf, buf_tokens

        if cur:
            emit(cur, sections)

        chunks = cleanup_tiny(chunks, book["book_id"], variant, max_tokens)
        all_chunks[variant] = chunks

        for c in chunks:
            sec_idx = int(c["parent_id"].rsplit(":", 1)[-1])
            sec = sections[sec_idx]
            pid = c["parent_id"]
            if pid not in all_parents:
                # page range and tokens for the dominant section
                fp = pages[sec["start"]] if sec["start"] < len(pages) else None
                lp = pages[sec["end"]] if sec["end"] < len(pages) else None
                all_parents[pid] = {
                    "parent_id": pid, "book_id": book["book_id"],
                    "page_start": fp.get("page_num") if fp else None,
                    "page_end": lp.get("page_num") if lp else None,
                    "shamela_page_start": fp.get("shamela_page_id") if fp else None,
                    "shamela_page_end": lp.get("shamela_page_id") if lp else None,
                    "heading": sec["heading"], "heading_path": sec["heading_path"],
                    "token_count": sec_token_total[sec_idx], "text": None,
                    "pipeline_version": PIPELINE_VERSION,
                }

    return {"pages": len(pages), "sections": len(sections), "chunks": all_chunks, "parents": all_parents}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--books", type=str, default="")
    ap.add_argument("--variants", type=str, default="c450v2,c850v2")
    args = ap.parse_args()
    conn = connect(DB_PATH)
    ids = [int(x) for x in args.books.split(",") if x.strip()] if args.books else [
        r["book_id"] for r in conn.execute("SELECT book_id FROM books WHERE is_pilot=1 ORDER BY book_id")
    ]
    variants = {k: VARIANTS[k] for k in args.variants.split(",") if k.strip()}
    t0 = time.time()
    counter = TokenCounter()
    print(f"tokenizer loaded in {time.time()-t0:.1f}s; books={len(ids)}; variants={list(variants)}", flush=True)
    total = 0
    for bid in ids:
        book = dict(conn.execute("SELECT * FROM books WHERE book_id=?", (bid,)).fetchone())
        t = time.time()
        res = chunk_book_v2(book, counter, variants)
        for variant in variants:
            conn.execute("DELETE FROM chunks WHERE book_id=? AND variant=?", (bid, variant))
        conn.execute("DELETE FROM parents WHERE book_id=?", (bid,))
        for pid, p in res["parents"].items():
            conn.execute(
                """INSERT OR REPLACE INTO parents(parent_id,book_id,page_start,page_end,shamela_page_start,shamela_page_end,
                    heading,heading_path,text,token_count,content_class,pipeline_version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (p["parent_id"], p["book_id"], p["page_start"], p["page_end"], p["shamela_page_start"], p["shamela_page_end"],
                 p["heading"], p["heading_path"], p["text"], p["token_count"], None, p["pipeline_version"]),
            )
        for variant, chunks in res["chunks"].items():
            for c in chunks:
                conn.execute(
                    """INSERT OR REPLACE INTO chunks(chunk_id,variant,book_id,chunk_index,parent_id,text,embed_text,lexical_text,
                        token_count,char_count,page_start,page_end,shamela_page_start,shamela_page_end,parts,heading,heading_path,
                        unit_type,has_footnotes,content_class,pipeline_version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (c["chunk_id"], c["variant"], c["book_id"], c["chunk_index"], c["parent_id"], c["text"], c["embed_text"],
                     c["lexical_text"], c["token_count"], c["char_count"], c["page_start"], c["page_end"],
                     c["shamela_page_start"], c["shamela_page_end"], c["parts"], c["heading"], c["heading_path"],
                     c["unit_type"], c["has_footnotes"], None, PIPELINE_VERSION),
                )
            total += len(chunks)
        conn.commit()
        counts = {v: len(res["chunks"][v]) for v in variants}
        tiny = {v: sum(1 for c in res["chunks"][v] if c["token_count"] < 50) for v in variants}
        avg = {v: round(sum(c["token_count"] for c in res["chunks"][v]) / max(1, len(res["chunks"][v]))) for v in variants}
        print(f"{bid:>5} pages={res['pages']:>5} sections={res['sections']:>4} chunks={counts} tiny<50={tiny} avg={avg} ({time.time()-t:.1f}s) {book['title_ar'][:40]}", flush=True)
    conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES ('chunk_pipeline_v2',?)", (PIPELINE_VERSION,))
    conn.commit()
    print(f"done total={total} elapsed={time.time()-t0:.1f}s")
    conn.close()


if __name__ == "__main__":
    main()
