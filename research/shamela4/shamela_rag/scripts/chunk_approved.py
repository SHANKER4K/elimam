"""Build full approved-corpus chunks (variant fc450, c450 + context later).

- hadith/athar books with units_v2 status 'ok': one chunk per numbered unit
  (isnad+matn together; split only if >450 normalized tokens).
- all other approved books (and weak/no-numbered hadith/athar books):
  TOC-aware chunker v2 via chunk_pilot_v2.chunk_book_v2 (patched to read
  data/approved_books and batch tokenization).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, DB_PATH, clean_markup, connect, normalize_arabic  # noqa: E402
import chunk_pilot_v2 as cp2  # noqa: E402
from chunk_pilot import TokenCounter, split_long_text  # noqa: E402

VARIANT = "fc450"
MAX_TOKENS = 450
OVERLAP = 60
SENT_SPLIT_RE = re.compile(r"(?<=[.!؟?؛;])\s+|\n+")
PIPELINE_VERSION = "approved_fc450_v1"


def fast_make_items(page_text: str, counter: TokenCounter) -> list[dict]:
    paragraphs = [p.strip() for p in re.split(r"\n+", page_text) if p.strip()]
    pieces = []
    for para in paragraphs:
        sents = [s.strip() for s in SENT_SPLIT_RE.split(para) if s.strip()] or [para]
        pieces.extend(sents)
    if not pieces:
        return []
    norms = [normalize_arabic(s) for s in pieces]
    counts = []
    for i in range(0, len(norms), 128):
        chunk = norms[i:i + 128]
        counts.extend(counter.tok(chunk, add_special_tokens=False, truncation=False, return_length=True)["length"])
    items = []
    for orig, norm, nt in zip(pieces, norms, counts):
        if nt == 0:
            continue
        if nt <= MAX_TOKENS:
            items.append({"orig": orig, "norm": norm, "nt": nt})
        else:
            for piece in split_long_text(orig, counter, MAX_TOKENS):
                n2 = normalize_arabic(piece)
                t2 = counter.count(n2)
                if t2:
                    items.append({"orig": piece, "norm": n2, "nt": t2})
    return items


def batch_count(counter: TokenCounter, texts: list[str]) -> list[int]:
    out = []
    for i in range(0, len(texts), 128):
        out.extend(counter.tok(texts[i:i + 128], add_special_tokens=False, truncation=False, return_length=True)["length"])
    return out


def unit_chunks(conn, book: dict, counter: TokenCounter) -> list[dict]:
    rows = [dict(r) for r in conn.execute("SELECT * FROM units_v2 WHERE book_id=? ORDER BY unit_id", (book["book_id"],))]
    if not rows:
        return []
    counts = batch_count(counter, [r["norm_text"] for r in rows])
    chunks: list[dict] = []
    coll = book["collection"]
    label = "حديث" if coll == "hadith" else "أثر"
    for r, nt in zip(rows, counts):
        pieces = []
        if nt <= MAX_TOKENS:
            pieces = [(r["text"], r["norm_text"], nt)]
        else:
            for orig in split_long_text(r["text"], counter, MAX_TOKENS):
                norm = normalize_arabic(orig)
                t = counter.count(norm)
                if t:
                    pieces.append((orig, norm, t))
        num = r["unit_number_raw"] or ""
        sec = r["section"] or ""
        heading = f"{label} {num}".strip() + (f" — {sec}" if sec else "")
        heading_path = f"{sec} > {label} {num}" if sec else f"{label} {num}"
        for orig, norm, t in pieces:
            chunks.append({
                "chunk_id": f"{book['book_id']}:{VARIANT}:{len(chunks):05d}",
                "variant": VARIANT, "book_id": book["book_id"], "chunk_index": len(chunks),
                "parent_id": None, "text": orig, "embed_text": norm, "lexical_text": norm,
                "token_count": t, "char_count": len(orig),
                "page_start": r["page_start"], "page_end": r["page_end"],
                "shamela_page_start": r["shamela_page_start"], "shamela_page_end": r["shamela_page_end"],
                "parts": None, "heading": heading, "heading_path": heading_path,
                "unit_type": coll, "has_footnotes": 0, "content_class": "hadith_collection" if coll == "hadith" else "athar_collection",
                "unit_number_raw": r["unit_number_raw"],
            })
    return chunks


def insert_chunks(conn, chunks: list[dict]) -> None:
    for c in chunks:
        conn.execute(
            """INSERT OR REPLACE INTO chunks(chunk_id,variant,book_id,chunk_index,parent_id,text,embed_text,lexical_text,
                token_count,char_count,page_start,page_end,shamela_page_start,shamela_page_end,parts,heading,heading_path,
                unit_type,has_footnotes,content_class,pipeline_version)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (c["chunk_id"], c["variant"], c["book_id"], c["chunk_index"], c.get("parent_id"), c["text"],
             c["embed_text"], c["lexical_text"], c["token_count"], c["char_count"], c["page_start"], c["page_end"],
             c["shamela_page_start"], c["shamela_page_end"], c.get("parts"), c["heading"], c["heading_path"],
             c["unit_type"], c.get("has_footnotes", 0), c.get("content_class"), PIPELINE_VERSION),
        )



def toc_chunks_fast(book: dict, counter: TokenCounter, variant: str) -> list[dict]:
    bid = book["book_id"]
    base = DATA / "approved_books" / str(bid)
    pages_raw = [json.loads(l) for l in open(base / "pages.jsonl", encoding="utf-8") if l.strip()]
    pages_raw.sort(key=lambda p: p["shamela_page_id"])
    toc = [json.loads(l) for l in open(base / "toc.jsonl", encoding="utf-8") if l.strip()]
    pages = []
    page_has_fn = []
    pieces = []
    for pi, p in enumerate(pages_raw):
        body = clean_markup(p.get("body") or "")
        foot = clean_markup(p.get("footnotes") or "")
        pages.append(p)
        page_has_fn.append(1 if foot else 0)
        text = body + ("\n" + foot if foot else "")
        for para in re.split(r"\n+", text):
            para = para.strip()
            if not para:
                continue
            sents = [x.strip() for x in SENT_SPLIT_RE.split(para) if x.strip()] or [para]
            for sent in sents:
                pieces.append((pi, sent, normalize_arabic(sent)))
    counts = batch_count(counter, [x[2] for x in pieces])
    page_items: list[list[dict]] = [[] for _ in pages]
    for (pi, orig, norm), nt in zip(pieces, counts):
        if nt == 0:
            continue
        if nt <= MAX_TOKENS:
            page_items[pi].append({"orig": orig, "norm": norm, "nt": nt})
        else:
            for sub in split_long_text(orig, counter, MAX_TOKENS):
                n2 = normalize_arabic(sub)
                t2 = counter.count(n2)
                if t2:
                    page_items[pi].append({"orig": sub, "norm": n2, "nt": t2})
    sections = cp2.build_sections(toc, pages, book["title_ar"])
    chunks: list[dict] = []

    def emit(items, secs):
        if not items:
            return
        weights = defaultdict(int)
        for it in items:
            weights[it["sec_idx"]] += it["nt"]
        dom = max(weights, key=weights.get)
        sec = secs[dom]
        idx = len(chunks)
        p_first = pages[items[0]["page_idx"]]; p_last = pages[items[-1]["page_idx"]]
        parts = []
        for it in items:
            pv = pages[it["page_idx"]].get("part")
            if pv is not None and str(pv) not in parts:
                parts.append(str(pv))
        original = "\n".join(it["orig"] for it in items)
        norm = " ".join(it["norm"] for it in items)
        chunks.append({
            "chunk_id": f"{bid}:{variant}:{idx:05d}", "variant": variant, "book_id": bid, "chunk_index": idx,
            "parent_id": f"{bid}:{variant}:sec:{dom}", "text": original, "embed_text": norm, "lexical_text": norm,
            "token_count": sum(it["nt"] for it in items), "char_count": len(original),
            "page_start": p_first.get("page_num"), "page_end": p_last.get("page_num"),
            "shamela_page_start": p_first.get("shamela_page_id"), "shamela_page_end": p_last.get("shamela_page_id"),
            "parts": ",".join(parts) if parts else None, "heading": sec["heading"], "heading_path": sec["heading_path"],
            "unit_type": "section", "has_footnotes": 1 if any(page_has_fn[it["page_idx"]] for it in items) else 0,
        })

    cur, cur_tokens = [], 0
    blank_items = []
    cur_sec = None
    # simplified streaming identical to chunk_pilot_v2 (single variant)
    cur = []; cur_tokens = 0
    for sec in sections:
        items = []
        for pi in range(sec["start"], sec["end"] + 1):
            for it in page_items[pi]:
                items.append({**it, "page_idx": pi, "sec_idx": sec["sec_idx"]})
        if not items:
            continue
        total = sum(it["nt"] for it in items)
        if total <= MAX_TOKENS:
            if cur and cur_tokens + total > MAX_TOKENS:
                emit(cur, sections); cur, cur_tokens = [], 0
            cur.extend(items); cur_tokens += total
        else:
            pos = 0
            if cur:
                while pos < len(items) and cur_tokens + items[pos]["nt"] <= MAX_TOKENS:
                    cur.append(items[pos]); cur_tokens += items[pos]["nt"]; pos += 1
                emit(cur, sections); cur, cur_tokens = [], 0
            buf, buf_tokens = [], 0
            for it in items[pos:]:
                if buf and buf_tokens + it["nt"] > MAX_TOKENS:
                    emit(buf, sections)
                    tail, tail_tokens = [], 0
                    for prev in reversed(buf):
                        if tail_tokens + prev["nt"] <= OVERLAP:
                            tail.insert(0, prev); tail_tokens += prev["nt"]
                        else:
                            break
                    while tail and tail_tokens + it["nt"] > MAX_TOKENS:
                        rem = tail.pop(0); tail_tokens -= rem["nt"]
                    buf, buf_tokens = tail, tail_tokens
                buf.append(it); buf_tokens += it["nt"]
            cur, cur_tokens = buf, buf_tokens
    if cur:
        emit(cur, sections)
    return cp2.cleanup_tiny(chunks, bid, variant, MAX_TOKENS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--books", default="")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--variant", default="fc450")
    ap.add_argument("--db", default=str(DB_PATH))
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--read-db", default="")
    args = ap.parse_args()
    global VARIANT
    VARIANT = args.variant
    conn = connect(Path(args.db))
    conn.execute("PRAGMA foreign_keys=OFF")
    read_conn = connect(Path(args.read_db)) if args.read_db else conn
    cp2.PILOT = DATA / "approved_books"
    cp2.make_items = fast_make_items

    if args.reset:
        conn.execute("DELETE FROM chunks WHERE variant=?", (VARIANT,)); conn.commit()

    if args.books:
        ids = [int(x) for x in args.books.split(",") if x.strip()]
        books = [dict(r) for r in read_conn.execute(
            f"SELECT ab.* FROM approved_books ab WHERE book_id IN ({','.join('?'*len(ids))}) ORDER BY book_id", ids)]
    else:
        books = [dict(r) for r in read_conn.execute("SELECT * FROM approved_books ORDER BY book_id")]
    if args.num_shards > 1:
        books = [b for b in books if (b["book_id"] % args.num_shards) == args.shard_index]
    if args.limit:
        books = books[:args.limit]
    unit_ok = {r["book_id"] for r in read_conn.execute("SELECT book_id FROM unit_extraction_stats_v2 WHERE status='ok'")}
    counter = TokenCounter()
    print(f"books={len(books)} variant={VARIANT} tokenizer ready", flush=True)
    t0 = time.time()
    n_total = 0
    for i, book in enumerate(books, 1):
        bid = book["book_id"]
        t = time.time()
        if book["collection"] in ("hadith", "athar") and bid in unit_ok:
            chunks = unit_chunks(read_conn, book, counter)
            mode = "units"
        else:
            chunks = toc_chunks_fast(dict(book), counter, VARIANT)
            for c in chunks:
                c["pipeline_version"] = PIPELINE_VERSION
                c["content_class"] = book.get("content_class")
            mode = "toc"
        conn.execute("DELETE FROM chunks WHERE book_id=? AND variant=?", (bid, VARIANT))
        insert_chunks(conn, chunks)
        conn.commit()
        n_total += len(chunks)
        if i <= 3 or i % 25 == 0 or (time.time() - t) > 20:
            print(f"{i}/{len(books)} book={bid} {mode} chunks={len(chunks)} elapsed_book={time.time()-t:.1f}s total={n_total} total_elapsed={time.time()-t0:.1f}s", flush=True)
    print(f"done books={len(books)} chunks={n_total} elapsed={time.time()-t0:.1f}s", flush=True)
    conn.close()


if __name__ == "__main__":
    main()
