"""Extract numbered hadith/athar units from approved books (hadith + athar collections).

Method v1: conservative line-start numbering regex + page/TOC section tracking.
Units are stored in SQLite `units` with source page anchors. Works without
network; reads data/approved_books/<book_id>/{pages,toc}.jsonl.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, connect, clean_markup, normalize_arabic  # noqa: E402

AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
NUMBER_START_RE = re.compile(
    r"^\s*(?:"
    r"(?:\(\s*|\[\s*)([0-9٠-٩۰-۹]{1,5})(?:\s*\)|\s*\])\s*[-–—:\.]?\s+"
    r"|([0-9٠-٩۰-۹]{1,5})\s*[-–—:\.]\s+"
    r"|حديث\s*(?:رقم)?\s*([0-9٠-٩۰-۹]{1,5})\s*[-–—:\.]?\s+"
    r")(.+)$"
)
HADITH_NARR_RE = re.compile(r"حدثنا|حدثني|أخبرنا|أخبرني|أنبأنا|أنبأني|قال رسول الله|أن رسول الله|عن النبي|سمعت رسول الله|سمعت النبي|سمعت أبا|قال ﷺ|قال عليه الصلاة")
ATHAR_NARR_RE = re.compile(r"حدثنا|حدثني|أخبرنا|أخبرني|أنبأنا|سمعت|سألت|قلت|عن .{0,45}? قال|ذكر |روى |قال أبي|قال أحمد|قال عبد الله|قال إسحاق|قال الإمام|قال الخلال|قال الآجري|قال ابن|قال شيخ الإسلام")

UNIT_SCHEMA = """
CREATE TABLE IF NOT EXISTS units_v2 (
    unit_id TEXT PRIMARY KEY,
    book_id INTEGER NOT NULL,
    collection TEXT NOT NULL,
    unit_type TEXT NOT NULL,
    unit_number_raw TEXT,
    unit_number_int INTEGER,
    numbering_scheme TEXT,
    section TEXT,
    page_start INTEGER,
    page_end INTEGER,
    shamela_page_start INTEGER,
    shamela_page_end INTEGER,
    text TEXT NOT NULL,
    norm_text TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    extraction_method TEXT NOT NULL,
    confidence REAL,
    pipeline_version TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_units_v2_book ON units_v2(book_id);
CREATE TABLE IF NOT EXISTS unit_extraction_stats_v2 (
    book_id INTEGER PRIMARY KEY,
    collection TEXT,
    units INTEGER,
    numbered_lines INTEGER,
    median_chars REAL,
    monotonic_ratio REAL,
    status TEXT,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def load_toc_sections(book_id: int, page_id_to_idx: dict[int, int], pages: list[dict]) -> dict[int, str]:
    """Map page index -> nearest preceding TOC heading path (best effort)."""
    toc_path = DATA / "approved_books" / str(book_id) / "toc.jsonl"
    if not toc_path.exists():
        return {}
    try:
        toc = [json.loads(l) for l in open(toc_path, encoding="utf-8") if l.strip()]
    except Exception:
        return {}
    by_tid = {e.get("title_id"): e for e in toc if e.get("title_id") is not None}
    anchors: dict[int, str] = {}
    for e in toc:
        pi = page_id_to_idx.get(e.get("page_id"))
        if pi is None:
            continue
        # build short path
        chain = []
        cur = e
        seen = set()
        while cur is not None and cur.get("title_id") not in seen:
            seen.add(cur.get("title_id"))
            t = (cur.get("title_text") or "").strip()
            if t and t not in chain:
                chain.append(t)
            pid = cur.get("parent_id")
            cur = by_tid.get(pid) if pid is not None else None
        chain.reverse()
        anchors[pi] = " > ".join(chain[-2:]) if chain else ""
    if not anchors:
        return {}
    out = {}
    last = ""
    for i in range(len(pages)):
        if i in anchors and anchors[i]:
            last = anchors[i]
        out[i] = last
    return out


def parse_int(s: str | None) -> int | None:
    if not s:
        return None
    try:
        return int(s.translate(AR_DIGITS))
    except Exception:
        return None


def extract_book(book_id: int, collection: str) -> dict:
    d = DATA / "approved_books" / str(book_id)
    pages = [json.loads(l) for l in open(d / "pages.jsonl", encoding="utf-8") if l.strip()]
    pages.sort(key=lambda p: p["shamela_page_id"])
    page_id_to_idx = {p["page_id"]: i for i, p in enumerate(pages)}
    sections = load_toc_sections(book_id, page_id_to_idx, pages)

    units = []
    numbered_lines = 0
    cur = None
    cur_lines: list[str] = []
    unit_seq = 0

    def finish():
        nonlocal cur, cur_lines, unit_seq
        if cur is not None:
            text = "\n".join(cur_lines).strip()
            kw = HADITH_NARR_RE if collection == "hadith" else ATHAR_NARR_RE
            norm = normalize_arabic(text)
            if len(text) >= 25 and kw.search(norm):
                unit_seq += 1
                units.append({**cur, "text": text, "norm_text": norm, "char_count": len(text)})
        cur, cur_lines = None, []

    for pi, p in enumerate(pages):
        body = clean_markup(p.get("body") or "")
        if not body:
            continue
        pnum = p.get("page_num")
        spid = p.get("shamela_page_id")
        section = sections.get(pi) or ""
        for line in body.splitlines():
            line = line.strip()
            if not line:
                continue
            m = NUMBER_START_RE.match(line)
            if m:
                num_raw = m.group(1) or m.group(2) or m.group(3)
                # Avoid matching obvious footnote/bullet sequences if line is tiny
                rest = m.group(4) or ""
                numbered_lines += 1
                finish()
                cur = {
                    "num_raw": num_raw, "num_int": parse_int(num_raw),
                    "page_start": pnum, "page_end": pnum,
                    "shamela_page_start": spid, "shamela_page_end": spid,
                    "section": section,
                }
                cur_lines = [line]
            else:
                if cur is not None:
                    cur_lines.append(line)
                    cur["page_end"] = pnum
                    cur["shamela_page_end"] = spid
    finish()

    # stats
    number_vals = [u["num_int"] for u in units if u["num_int"] is not None]
    inc = sum(1 for a, b in zip(number_vals, number_vals[1:]) if b >= a)
    mono = inc / max(1, len(number_vals) - 1) if len(number_vals) > 1 else 0.0
    med = statistics.median([u["char_count"] for u in units]) if units else 0.0
    if units and len(units) >= 5 and mono >= 0.75:
        status = "ok"
    elif units:
        status = "weak"
    else:
        status = "no_numbered_units"
    return {
        "book_id": book_id, "collection": collection, "units": units,
        "numbered_lines": numbered_lines, "median_chars": med, "monotonic_ratio": mono, "status": status,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--books", default="", help="comma-separated book ids (default: all approved hadith+athar)")
    ap.add_argument("--collections", default="hadith,athar")
    args = ap.parse_args()
    conn = connect()
    conn.executescript(UNIT_SCHEMA)
    if args.books:
        rows = [dict(r) for r in conn.execute(
            f"SELECT book_id, collection FROM approved_books WHERE book_id IN ({','.join('?'*len(args.books.split(',')))})",
            [int(x) for x in args.books.split(",")],
        )]
    else:
        colls = [c.strip() for c in args.collections.split(",") if c.strip()]
        rows = [dict(r) for r in conn.execute(
            f"SELECT book_id, collection FROM approved_books WHERE collection IN ({','.join('?'*len(colls))}) ORDER BY book_id",
            colls,
        )]
    t0 = time.time()
    total_units = 0
    status_counts = defaultdict(int)
    for i, r in enumerate(rows, 1):
        bid = r["book_id"]; coll = r["collection"]
        t = time.time()
        res = extract_book(bid, coll)
        conn.execute("DELETE FROM units_v2 WHERE book_id=?", (bid,))
        for j, u in enumerate(res["units"]):
            uid = f"{bid}:{coll}:{j:05d}"
            conn.execute(
                """INSERT OR REPLACE INTO units_v2(unit_id,book_id,collection,unit_type,unit_number_raw,unit_number_int,
                    numbering_scheme,section,page_start,page_end,shamela_page_start,shamela_page_end,text,norm_text,
                    char_count,extraction_method,confidence,pipeline_version)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (uid, bid, coll, "hadith" if coll == "hadith" else "athar", u["num_raw"], u["num_int"],
                 "printed_local", u["section"], u["page_start"], u["page_end"], u["shamela_page_start"],
                 u["shamela_page_end"], u["text"], u["norm_text"], u["char_count"], "regex_numbered_v1",
                 res["monotonic_ratio"], "units_v2"),
            )
        conn.execute(
            """INSERT OR REPLACE INTO unit_extraction_stats_v2(book_id,collection,units,numbered_lines,median_chars,monotonic_ratio,status)
               VALUES (?,?,?,?,?,?,?)""",
            (bid, coll, len(res["units"]), res["numbered_lines"], res["median_chars"], res["monotonic_ratio"], res["status"]),
        )
        conn.commit()
        total_units += len(res["units"]); status_counts[res["status"]] += 1
        if i <= 5 or i % 25 == 0 or res["status"] != "ok":
            print(f"{i}/{len(rows)} book={bid} coll={coll} units={len(res['units'])} numbered_lines={res['numbered_lines']} med={res['median_chars']:.0f} mono={res['monotonic_ratio']:.2f} {res['status']} ({time.time()-t:.1f}s)", flush=True)
    print(f"done books={len(rows)} units={total_units} statuses={dict(status_counts)} elapsed={time.time()-t0:.1f}s", flush=True)
    conn.close()


if __name__ == "__main__":
    main()
