"""Pilot chunker for Shamela4.

Two variants:
  c450: max 450 normalized Mizan tokens (paired with max_seq_length=512)
  c850: max 850 normalized Mizan tokens (paired with max_seq_length=1024)

Pipeline per book:
  pages.jsonl -> sort by shamela_page_id -> body + footnotes -> clean markup
  -> paragraph/sentence items (<=450 normalized tokens each)
  -> TOC section anchors -> greedy merge of short sections / split of long sections
  -> SQLite chunks + parent section metadata.

Text stored:
  text        clean original (diacritics kept) for display/citation
  embed_text  normalized Arabic (diacritics/tatweel stripped) used for embeddings
  lexical_text same as embed_text (used for BM25 sparse vectors)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DB_PATH, PILOT, clean_markup, connect, normalize_arabic  # noqa: E402

SENT_SPLIT_RE = re.compile(r"(?<=[.!؟?؛;])\s+|\n+")

VARIANTS = {
    "c450": {"max_tokens": 450, "overlap_tokens": 60},
    "c850": {"max_tokens": 850, "overlap_tokens": 100},
}
BASE_PIECE_MAX = 450
PIPELINE_VERSION = "pilot_chunk_v1"


class TokenCounter:
    def __init__(self) -> None:
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained("ALJIACHI/Mizan-Embeddings-0.1B")

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tok(text, add_special_tokens=False, truncation=False)["input_ids"])


def split_long_text(text: str, counter: TokenCounter, max_tokens: int = BASE_PIECE_MAX) -> list[str]:
    """Split one oversized sentence/paragraph into <= max_tokens pieces by words."""
    words = text.split()
    if not words:
        return []
    pieces: list[str] = []
    cur: list[str] = []
    for w in words:
        trial = cur + [w]
        if cur and counter.count(" ".join(trial)) > max_tokens:
            pieces.append(" ".join(cur))
            cur = [w]
        else:
            cur = trial
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def make_items(page_text: str, counter: TokenCounter) -> list[dict]:
    """Turn one cleaned page into paragraph/sentence items with normalized token counts."""
    items: list[dict] = []
    paragraphs = [p.strip() for p in re.split(r"\n+", page_text) if p.strip()]
    for para in paragraphs:
        sentences = [s.strip() for s in SENT_SPLIT_RE.split(para) if s.strip()] or [para]
        for sent in sentences:
            norm = normalize_arabic(sent)
            nt = counter.count(norm)
            if nt == 0:
                continue
            if nt <= BASE_PIECE_MAX:
                items.append({"orig": sent, "norm": norm, "nt": nt})
            else:
                for piece in split_long_text(sent, counter, BASE_PIECE_MAX):
                    n2 = normalize_arabic(piece)
                    t2 = counter.count(n2)
                    if t2:
                        items.append({"orig": piece, "norm": n2, "nt": t2})
    return items


def toc_path(entry: dict, by_tid: dict[int, dict]) -> tuple[list[str], int]:
    chain: list[str] = []
    depth = 0
    seen = set()
    cur = entry
    while cur is not None and cur["title_id"] not in seen:
        seen.add(cur["title_id"])
        t = (cur.get("title_text") or "").strip()
        if t and t not in chain:
            chain.append(t)
        pid = cur.get("parent_id")
        cur = by_tid.get(pid) if pid is not None else None
        depth += 1
    chain.reverse()
    return chain, depth


def build_sections(toc: list[dict], pages: list[dict], book_title: str) -> list[dict]:
    """Return sections with page index ranges and heading paths from TOC anchors."""
    page_pos = {p["page_id"]: i for i, p in enumerate(pages)}
    by_tid = {e["title_id"]: e for e in toc if e.get("title_id") is not None}

    anchors: dict[int, list[dict]] = defaultdict(list)
    for e in toc:
        pi = page_pos.get(e.get("page_id"))
        if pi is None:
            continue
        anchors[pi].append(e)

    if not anchors:
        return [{
            "sec_idx": 0, "start": 0, "end": len(pages) - 1,
            "heading": book_title, "heading_path": book_title,
        }]

    starts = sorted(anchors)
    sections: list[dict] = []
    # Pages before the first anchor (if any) form an initial section.
    if starts[0] > 0:
        sections.append({
            "sec_idx": 0, "start": 0, "end": starts[0] - 1,
            "heading": book_title, "heading_path": book_title,
        })
    for j, start in enumerate(starts):
        end = (starts[j + 1] - 1) if j + 1 < len(starts) else len(pages) - 1
        entries = anchors[start]
        scored = []
        for e in entries:
            chain, depth = toc_path(e, by_tid)
            if chain:
                scored.append((depth, chain, e))
        if scored:
            max_depth = max(x[0] for x in scored)
            chosen = [x for x in scored if x[0] == max_depth]
            # If several deepest entries share the page, use the latest title id as leaf.
            chosen.sort(key=lambda x: x[2].get("title_id") or 0)
            chain = chosen[-1][1]
            if len(chosen) > 1:
                extra = [x[1][-1] for x in chosen[:-1] if x[1][-1] not in chain]
                if extra:
                    chain = chain + [" / ".join(extra)]
        else:
            chain = [book_title]
        sections.append({
            "sec_idx": len(sections),
            "start": start,
            "end": end,
            "heading": chain[-1],
            "heading_path": " > ".join(chain),
        })
    return sections


def chunk_book(book: dict, counter: TokenCounter, variants: dict) -> dict:
    pages_raw = [json.loads(l) for l in open(PILOT / str(book["book_id"]) / "pages.jsonl", encoding="utf-8")]
    pages_raw.sort(key=lambda p: p["shamela_page_id"])
    toc = [json.loads(l) for l in open(PILOT / str(book["book_id"]) / "toc.jsonl", encoding="utf-8")]

    pages = []
    page_items = []
    for p in pages_raw:
        body = clean_markup(p.get("body") or "")
        foot = clean_markup(p.get("footnotes") or "")
        text = body + ("\n" + foot if foot else "")
        items = make_items(text, counter)
        pages.append(p)
        page_items.append(items)

    sections = build_sections(toc, pages, book["title_ar"])

    def page_meta(p: dict) -> dict:
        return {
            "page_num": p.get("page_num"),
            "shamela_page_id": p.get("shamela_page_id"),
            "part": p.get("part"),
            "shamela_page_id_norm": p.get("shamela_page_id"),
        }

    out: dict[str, list[dict]] = {v: [] for v in variants}
    parents: dict[str, dict] = {}

    for variant, cfg in variants.items():
        max_tokens = cfg["max_tokens"]
        overlap_tokens = cfg["overlap_tokens"]
        chunks: list[dict] = []

        book_parent_id = f"{book['book_id']}:{variant}:sec:0"
        # parent metadata stored once per section for this variant's parent id
        def emit(items: list[dict], sec: dict) -> None:
            if not items:
                return
            idx = len(chunks)
            p_first = pages[items[0]["page_idx"]]
            p_last = pages[items[-1]["page_idx"]]
            parts = []
            for it in items:
                pv = pages[it["page_idx"]].get("part")
                if pv is not None and pv not in parts:
                    parts.append(str(pv))
            original = "\n".join(it["orig"] for it in items)
            norm = " ".join(it["norm"] for it in items)
            chunks.append({
                "chunk_id": f"{book['book_id']}:{variant}:{idx:05d}",
                "variant": variant,
                "book_id": book["book_id"],
                "chunk_index": idx,
                "parent_id": f"{book['book_id']}:{variant}:sec:{sec['sec_idx']}",
                "text": original,
                "embed_text": norm,
                "lexical_text": norm,
                "token_count": sum(it["nt"] for it in items),
                "char_count": len(original),
                "page_start": p_first.get("page_num"),
                "page_end": p_last.get("page_num"),
                "shamela_page_start": p_first.get("shamela_page_id"),
                "shamela_page_end": p_last.get("shamela_page_id"),
                "parts": ",".join(parts) if parts else None,
                "heading": sec["heading"],
                "heading_path": sec["heading_path"],
                "unit_type": "section",
                "has_footnotes": 1 if any(
                    1 for _ in []  # placeholder replaced below
                ) else 0,
            })

        # attach page_idx to items
        sec_items: list[tuple[dict, list[dict]]] = []
        for sec in sections:
            items = []
            has_fn = False
            for pi in range(sec["start"], sec["end"] + 1):
                for it in page_items[pi]:
                    it2 = dict(it)
                    it2["page_idx"] = pi
                    items.append(it2)
                if clean_markup(pages[pi].get("footnotes") or ""):
                    has_fn = True
            sec_items.append((sec, items, has_fn))

        # parents metadata: sections that actually contribute
        for sec, items, has_fn in sec_items:
            if not items:
                continue
            pid = f"{book['book_id']}:{variant}:sec:{sec['sec_idx']}"
            first_page = pages[items[0]["page_idx"]]
            last_page = pages[items[-1]["page_idx"]]
            parents[pid] = {
                "parent_id": pid, "book_id": book["book_id"],
                "page_start": first_page.get("page_num"), "page_end": last_page.get("page_num"),
                "shamela_page_start": first_page.get("shamela_page_id"),
                "shamela_page_end": last_page.get("shamela_page_id"),
                "heading": sec["heading"], "heading_path": sec["heading_path"],
                "token_count": sum(it["nt"] for it in items),
                "text": None, "pipeline_version": PIPELINE_VERSION,
            }

        # streaming merge / split
        cur: list[dict] = []
        cur_tokens = 0
        cur_sec: dict | None = None
        cur_has_fn = False

        def flush_cur() -> None:
            nonlocal cur, cur_tokens, cur_sec, cur_has_fn
            if cur and cur_sec is not None:
                # has_footnotes: any page of chunk has footnotes
                fn = any(1 for _ in [])  # set before flush
                emit_with_fn(cur, cur_sec, cur_has_fn)
            cur, cur_tokens, cur_sec, cur_has_fn = [], 0, None, False

        def emit_with_fn(items: list[dict], sec: dict, has_fn: bool) -> None:
            emit(items, sec)
            chunks[-1]["has_footnotes"] = 1 if has_fn else 0

        for sec, items, sec_has_fn in sec_items:
            if not items:
                continue
            total = sum(it["nt"] for it in items)
            if total > max_tokens:
                flush_cur()
                buf: list[dict] = []
                buf_tokens = 0
                for it in items:
                    if buf and buf_tokens + it["nt"] > max_tokens:
                        emit_with_fn(buf, sec, sec_has_fn)
                        # overlap tail from previous buffer
                        tail: list[dict] = []
                        tail_tokens = 0
                        for prev in reversed(buf):
                            if tail_tokens + prev["nt"] <= overlap_tokens:
                                tail.insert(0, prev)
                                tail_tokens += prev["nt"]
                            else:
                                break
                        # ensure overlap tail leaves room for this item
                        while tail and tail_tokens + it["nt"] > max_tokens:
                            removed = tail.pop(0)
                            tail_tokens -= removed["nt"]
                        buf = tail
                        buf_tokens = tail_tokens
                    buf.append(it)
                    buf_tokens += it["nt"]
                if buf:
                    emit_with_fn(buf, sec, sec_has_fn)
            else:
                if cur and cur_tokens + total > max_tokens:
                    flush_cur()
                if not cur:
                    cur_sec = sec
                    cur_has_fn = sec_has_fn
                else:
                    cur_has_fn = cur_has_fn or sec_has_fn
                cur.extend(items)
                cur_tokens += total
        flush_cur()

        out[variant] = chunks

    return {"pages": len(pages), "sections": len(sections), "chunks": out, "parents": parents}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--books", type=str, default="", help="comma-separated book ids (default: all pilot)")
    ap.add_argument("--variants", type=str, default="c450,c850")
    args = ap.parse_args()

    conn = connect(DB_PATH)
    if args.books:
        ids = [int(x) for x in args.books.split(",") if x.strip()]
    else:
        ids = [r["book_id"] for r in conn.execute("SELECT book_id FROM books WHERE is_pilot=1 ORDER BY book_id")]
    variants = {k: VARIANTS[k] for k in args.variants.split(",") if k.strip()}

    t0 = time.time()
    counter = TokenCounter()
    print(f"tokenizer loaded in {time.time()-t0:.1f}s; books={len(ids)}; variants={list(variants)}", flush=True)

    total_chunks = 0
    for bid in ids:
        book = dict(conn.execute("SELECT * FROM books WHERE book_id=?", (bid,)).fetchone())
        t = time.time()
        res = chunk_book(book, counter, variants)
        # replace existing rows for this book/variant
        for variant in variants:
            conn.execute("DELETE FROM chunks WHERE book_id=? AND variant=?", (bid, variant))
        conn.execute("DELETE FROM parents WHERE book_id=?", (bid,))
        for pid, p in res["parents"].items():
            conn.execute(
                """INSERT OR REPLACE INTO parents(parent_id,book_id,page_start,page_end,shamela_page_start,
                    shamela_page_end,heading,heading_path,text,token_count,content_class,pipeline_version)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (p["parent_id"], p["book_id"], p["page_start"], p["page_end"], p["shamela_page_start"],
                 p["shamela_page_end"], p["heading"], p["heading_path"], p["text"], p["token_count"], None, p["pipeline_version"]),
            )
        for variant, chunks in res["chunks"].items():
            for c in chunks:
                conn.execute(
                    """INSERT OR REPLACE INTO chunks(chunk_id,variant,book_id,chunk_index,parent_id,text,embed_text,
                        lexical_text,token_count,char_count,page_start,page_end,shamela_page_start,shamela_page_end,
                        parts,heading,heading_path,unit_type,has_footnotes,content_class,pipeline_version)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (c["chunk_id"], c["variant"], c["book_id"], c["chunk_index"], c["parent_id"], c["text"],
                     c["embed_text"], c["lexical_text"], c["token_count"], c["char_count"], c["page_start"],
                     c["page_end"], c["shamela_page_start"], c["shamela_page_end"], c["parts"], c["heading"],
                     c["heading_path"], c["unit_type"], c["has_footnotes"], None, PIPELINE_VERSION),
                )
            total_chunks += len(chunks)
        conn.commit()
        counts = {v: len(res["chunks"][v]) for v in variants}
        avg = {v: round(sum(c["token_count"] for c in res["chunks"][v]) / max(1, len(res["chunks"][v]))) for v in variants}
        maxlen = {v: max((c["token_count"] for c in res["chunks"][v]), default=0) for v in variants}
        print(f"{bid:>5} pages={res['pages']:>5} sections={res['sections']:>4} chunks={counts} avg_tok={avg} max_tok={maxlen} ({time.time()-t:.1f}s) {book['title_ar'][:45]}", flush=True)

    conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES ('chunk_pipeline_version',?)", (PIPELINE_VERSION,))
    conn.commit()
    print(f"done: total chunks written={total_chunks} elapsed={time.time()-t0:.1f}s")
    conn.close()


if __name__ == "__main__":
    main()
