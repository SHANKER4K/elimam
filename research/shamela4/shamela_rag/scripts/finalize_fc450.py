#!/usr/bin/env python3
from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
OUT_DIR = ARTIFACTS / "approved_embed_inputs"
LEAN_DB = DATA / "fc450_chunks.sqlite"
MAIN_DB = DATA / "shamela_pilot.sqlite"
FINAL_GZ = OUT_DIR / "approved_fc450.jsonl.gz"
REPORT_PATH = ARTIFACTS / "fc450_final_report.json"
STATE_PATH = DATA / "fc450_finalize_state.json"

VARIANT = "fc450"
PARTS = 4
EXPECTED_PART_COUNTS = (376557, 430263, 386679, 365806)
EXPECTED_TOTAL = 1559305
MAX_PREFIX_TOKENS = 40
MAX_EMBED_TOKENS = 510
EDITION_SUFFIX_RE = re.compile(r"\s+-\s+(?:ط|ت|ن)\s+.*$")

LEAN_COLS = ["chunk_id", "book_id", "collection", "chunk_index", "text", "token_count",
             "embedding_token_count", "char_count", "page_start", "page_end",
             "shamela_page_start", "shamela_page_end", "heading", "heading_path",
             "unit_type", "has_footnotes", "content_class", "pipeline_version"]

KEY_FIELDS = ["chunk_id", "book_id", "collection", "chunk_index", "text", "token_count",
              "embedding_token_count", "char_count", "heading", "heading_path",
              "unit_type", "has_footnotes", "content_class", "pipeline_version"]

EMPTY_CHECK_FIELDS = ["chunk_id", "collection", "text", "unit_type", "pipeline_version"]


def log(msg: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)


def df_h(tag: str) -> str:
    res = subprocess.run(["df", "-h", str(ROOT)], capture_output=True, text=True, check=False)
    out = res.stdout.strip()
    log(f"df -h [{tag}]:\n{out}")
    return out


def human_size(n: int) -> str:
    value = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{n} B"


def part_db_path(i: int) -> Path:
    return DATA / f"fc450_part{i}.sqlite"


def part_gz_path(i: int) -> Path:
    return OUT_DIR / f"part{i}.jsonl.gz"


def delete_part_db(path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(path) + suffix)
        if p.exists():
            size = p.stat().st_size
            p.unlink()
            log(f"  deleted {p.name} ({human_size(size)})")


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"completed": {}, "in_progress": None}


def save_state(state: dict) -> None:
    tmp = STATE_PATH.with_suffix(STATE_PATH.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, STATE_PATH)


def clean_title(title: str) -> str:
    return EDITION_SUFFIX_RE.sub("", title or "").strip()


def load_main_metadata() -> tuple[dict[int, str], dict[int, str]]:
    uri = f"file:{MAIN_DB}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        titles = {int(bid): clean_title(t) for bid, t in conn.execute("SELECT book_id, title_ar FROM books")}
        collections = {int(bid): (c or "").strip()
                       for bid, c in conn.execute("SELECT book_id, collection FROM approved_books")}
    finally:
        conn.close()
    log(f"loaded metadata: {len(titles)} titles, {len(collections)} approved_books collections")
    return titles, collections


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        "ALJIACHI/Mizan-Embeddings-0.1B",
        local_files_only=True,
        clean_up_tokenization_spaces=False,
    )
    log(f"tokenizer loaded: {type(tok).__name__} fast={getattr(tok, 'is_fast', None)}")
    return tok


def build_prefix_cache(conn: sqlite3.Connection, titles: dict[int, str], tok) -> dict:
    cache: dict[tuple[int, str], tuple[str, int]] = {}
    t0 = time.time()
    cur = conn.execute(
        "SELECT DISTINCT book_id, heading_path, heading FROM chunks WHERE variant=?",
        (VARIANT,),
    )
    batches = 0
    while True:
        rows = cur.fetchmany(4096)
        if not rows:
            break
        pairs: list[tuple[tuple[int, str], str]] = []
        seen: set[tuple[int, str]] = set()
        for book_id, heading_path, heading in rows:
            bid = int(book_id)
            hp_raw = heading_path if heading_path else (heading or "")
            key = (bid, hp_raw or "")
            if key in cache or key in seen:
                continue
            seen.add(key)
            title = titles.get(bid)
            if not title:
                raise RuntimeError(f"missing clean title for book_id {bid}")
            hp = (heading_path or "").strip()
            if hp:
                comps = [p.strip() for p in hp.split(">") if p.strip()]
                leaf = " > ".join(comps[-2:]) if comps else ""
            else:
                leaf = (heading or "").strip()
            raw = f"{title} > {leaf}" if (leaf and leaf != title) else title
            raw = raw.strip()
            if not raw:
                raise RuntimeError(f"empty prefix_raw for book_id {bid} key {key!r}")
            pairs.append((key, raw))
        batches += 1
        if not pairs:
            continue
        encoded = tok([raw for _, raw in pairs], add_special_tokens=False, truncation=False)["input_ids"]
        trimmed: list[tuple[tuple[int, str], str]] = []
        for (key, raw), ids in zip(pairs, encoded):
            if len(ids) <= MAX_PREFIX_TOKENS:
                cache[key] = (raw, len(ids))
            else:
                prefix = tok.decode(ids[:MAX_PREFIX_TOKENS], skip_special_tokens=True).strip()
                if not prefix:
                    raise RuntimeError(f"empty trimmed prefix for key {key!r}")
                trimmed.append((key, prefix))
        if trimmed:
            reencoded = tok([p for _, p in trimmed], add_special_tokens=False, truncation=False)["input_ids"]
            for (key, prefix), ids in zip(trimmed, reencoded):
                p = prefix
                pids = ids
                while len(pids) > MAX_PREFIX_TOKENS:
                    p = tok.decode(pids[:MAX_PREFIX_TOKENS], skip_special_tokens=True).strip()
                    pids = tok(p, add_special_tokens=False, truncation=False)["input_ids"]
                if not p or not pids:
                    raise RuntimeError(f"empty final prefix for key {key!r}")
                cache[key] = (p, len(pids))
    max_pref = max(c for _, c in cache.values()) if cache else 0
    log(f"  prefix cache: {len(cache)} keys in {batches} batches, "
        f"max_prefix_tokens={max_pref}, {time.time() - t0:.1f}s")
    return cache


def apply_prefixes(conn: sqlite3.Connection, cache: dict) -> tuple[int, int, int]:
    t0 = time.time()
    last_rowid = 0
    updated = 0
    max_total = 0
    max_pref = 0
    while True:
        rows = conn.execute(
            """SELECT rowid, book_id, COALESCE(NULLIF(heading_path,''), heading, '') AS hp_key,
                      embed_text, token_count
               FROM chunks WHERE variant=? AND rowid>? ORDER BY rowid LIMIT 2000""",
            (VARIANT, last_rowid),
        ).fetchall()
        if not rows:
            break
        last_rowid = rows[-1][0]
        batch = []
        for rowid, book_id, hp_key, embed_text, token_count in rows:
            pre = cache.get((int(book_id), hp_key or ""))
            if pre is None:
                raise RuntimeError(f"prefix cache miss for book_id={book_id} heading={hp_key!r}")
            prefix, pc = pre
            emb_text = prefix + "\n" + embed_text
            if not emb_text:
                raise RuntimeError(f"empty embedding_text for rowid={rowid}")
            total = int(token_count) + pc
            if total > MAX_EMBED_TOKENS:
                raise RuntimeError(f"embedding_token_count {total} exceeds {MAX_EMBED_TOKENS} at rowid={rowid}")
            if total > max_total:
                max_total = total
            if pc > max_pref:
                max_pref = pc
            batch.append((emb_text, total, rowid))
        conn.executemany(
            "UPDATE chunks SET embedding_text=?, embedding_token_count=? WHERE rowid=?", batch
        )
        conn.commit()
        updated += len(rows)
        if updated % 100000 < len(rows):
            log(f"  updated {updated} rows ({time.time() - t0:.1f}s)")
    log(f"  update done: {updated} rows, max_embedding_token_count={max_total}, "
        f"max_prefix_tokens={max_pref}, {time.time() - t0:.1f}s")
    return updated, max_total, max_pref


def export_part_gz(conn: sqlite3.Connection, collections: dict[int, str], gz_path: Path) -> tuple[int, int]:
    t0 = time.time()
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_variant_book_chunk ON chunks(variant, book_id, chunk_index)")
    conn.commit()
    n = 0
    max_tok = 0
    with gzip.open(gz_path, "wt", encoding="utf-8", compresslevel=6) as f:
        cur = conn.execute(
            """SELECT chunk_id, book_id, chunk_index, embedding_token_count, embedding_text
               FROM chunks INDEXED BY idx_chunks_variant_book_chunk
               WHERE variant=? ORDER BY book_id, chunk_index""",
            (VARIANT,),
        )
        for chunk_id, book_id, chunk_index, etc, emb_text in cur:
            if emb_text is None or emb_text == "":
                raise RuntimeError(f"null/empty embedding_text for {chunk_id}")
            if etc is None:
                raise RuntimeError(f"null embedding_token_count for {chunk_id}")
            coll = collections.get(int(book_id))
            if not coll:
                raise RuntimeError(f"missing collection for book_id {book_id}")
            etc_int = int(etc)
            if etc_int > max_tok:
                max_tok = etc_int
            f.write(json.dumps({
                "chunk_id": chunk_id,
                "book_id": int(book_id),
                "collection": coll,
                "token_count": etc_int,
                "embed_text": emb_text,
            }, ensure_ascii=False) + "\n")
            n += 1
            if n % 100000 == 0:
                log(f"  exported {n} rows ({time.time() - t0:.1f}s)")
    log(f"  export done: {n} rows, max_token_count={max_tok}, {gz_path.stat().st_size} bytes, "
        f"{time.time() - t0:.1f}s")
    return n, max_tok


def count_gz_lines(path: Path) -> int:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return sum(1 for _ in f)


def create_lean_db(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=-131072")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("""
        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY,
            book_id INTEGER,
            collection TEXT,
            chunk_index INTEGER,
            text TEXT,
            token_count INTEGER,
            embedding_token_count INTEGER,
            char_count INTEGER,
            page_start INTEGER,
            page_end INTEGER,
            shamela_page_start INTEGER,
            shamela_page_end INTEGER,
            heading TEXT,
            heading_path TEXT,
            unit_type TEXT,
            has_footnotes INTEGER,
            content_class TEXT,
            pipeline_version TEXT
        )
    """)
    conn.commit()
    return conn


def maybe_add_part_columns(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(chunks)")}
    changed = False
    if "embedding_text" not in cols:
        conn.execute("ALTER TABLE chunks ADD COLUMN embedding_text TEXT")
        changed = True
        log("  added column embedding_text")
    if "embedding_token_count" not in cols:
        conn.execute("ALTER TABLE chunks ADD COLUMN embedding_token_count INTEGER")
        changed = True
        log("  added column embedding_token_count")
    if changed:
        conn.commit()


def insert_lean(lean_conn: sqlite3.Connection, part_conn: sqlite3.Connection,
                collections: dict[int, str]) -> int:
    t0 = time.time()
    select_sql = """SELECT chunk_id, book_id, chunk_index, text, token_count, embedding_token_count,
                           char_count, page_start, page_end, shamela_page_start, shamela_page_end,
                           heading, heading_path, unit_type, has_footnotes, content_class,
                           pipeline_version
                    FROM chunks WHERE variant=? ORDER BY rowid"""
    insert_sql = f"INSERT INTO chunks ({','.join(LEAN_COLS)}) VALUES ({','.join('?' * len(LEAN_COLS))})"
    cur = part_conn.execute(select_sql, (VARIANT,))
    n = 0
    while True:
        rows = cur.fetchmany(4000)
        if not rows:
            break
        batch = []
        for r in rows:
            (chunk_id, book_id, chunk_index, text, token_count, embedding_token_count,
             char_count, ps, pe, sps, spe, heading, heading_path, unit_type,
             has_footnotes, content_class, pipeline_version) = r
            coll = collections.get(int(book_id))
            if not coll:
                raise RuntimeError(f"missing collection for book_id {book_id}")
            if text is None or embedding_token_count is None:
                raise RuntimeError(f"null text/embedding_token_count for {chunk_id}")
            batch.append((chunk_id, int(book_id), coll, int(chunk_index), text, int(token_count),
                          int(embedding_token_count), int(char_count), ps, pe, sps, spe,
                          heading, heading_path, unit_type, int(has_footnotes),
                          content_class, pipeline_version))
        lean_conn.executemany(insert_sql, batch)
        lean_conn.commit()
        n += len(batch)
        if n % 100000 < len(batch):
            log(f"  lean inserted {n} rows ({time.time() - t0:.1f}s)")
    log(f"  lean insert done: {n} rows, {time.time() - t0:.1f}s")
    return n


def verify_final_gz(path: Path) -> dict:
    t0 = time.time()
    n = 0
    max_tok = 0
    min_tok = None
    seen: set[str] = set()
    samples = []
    required = {"chunk_id", "book_id", "collection", "token_count", "embed_text"}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            n += 1
            try:
                obj = json.loads(line)
            except Exception as exc:
                raise RuntimeError(f"invalid JSON at line {n}: {exc}") from exc
            if not isinstance(obj, dict) or not required.issubset(obj.keys()):
                raise RuntimeError(f"missing required keys at line {n}")
            cid = obj["chunk_id"]
            if not isinstance(cid, str) or not cid:
                raise RuntimeError(f"invalid chunk_id at line {n}")
            if cid in seen:
                raise RuntimeError(f"duplicate chunk_id {cid!r} at line {n}")
            seen.add(cid)
            if not isinstance(obj["book_id"], int):
                raise RuntimeError(f"invalid book_id at line {n}")
            coll = obj["collection"]
            if not isinstance(coll, str) or not coll:
                raise RuntimeError(f"invalid collection at line {n}")
            tok = obj["token_count"]
            if not isinstance(tok, int) or tok <= 0:
                raise RuntimeError(f"invalid token_count at line {n}: {tok!r}")
            if tok > MAX_EMBED_TOKENS:
                raise RuntimeError(f"token_count {tok} > {MAX_EMBED_TOKENS} at line {n}")
            emb = obj["embed_text"]
            if not isinstance(emb, str) or not emb:
                raise RuntimeError(f"empty embed_text at line {n}")
            if tok > max_tok:
                max_tok = tok
            if min_tok is None or tok < min_tok:
                min_tok = tok
            if len(samples) < 3:
                samples.append({
                    "chunk_id": cid,
                    "book_id": obj["book_id"],
                    "collection": coll,
                    "token_count": tok,
                    "embed_text_preview": emb[:300],
                })
            if n % 250000 == 0:
                log(f"  verified gz lines: {n} ({time.time() - t0:.1f}s)")
    log(f"final gz verified: lines={n}, unique_chunk_ids={len(seen)}, max_token_count={max_tok}, "
        f"min_token_count={min_tok}, {time.time() - t0:.1f}s")
    return {
        "lines": n,
        "unique_chunk_ids": len(seen),
        "max_token_count": max_tok,
        "min_token_count": min_tok,
        "samples": samples,
    }


def combine_part_gz() -> None:
    tmp = Path(str(FINAL_GZ) + ".tmp")
    total = 0
    with open(tmp, "wb") as out:
        for i in range(PARTS):
            p = part_gz_path(i)
            if not p.exists():
                raise RuntimeError(f"missing part gz {p}")
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out, length=1024 * 1024)
            total += p.stat().st_size
            log(f"  concatenated {p.name} ({p.stat().st_size} bytes)")
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, FINAL_GZ)
    log(f"combined multi-member gz written: {FINAL_GZ} ({FINAL_GZ.stat().st_size} bytes, "
        f"sum part bytes={total})")


def finish(lean_conn: sqlite3.Connection, titles: dict[int, str], state: dict) -> None:
    lean_conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_book_id ON chunks(book_id)")
    lean_conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_collection ON chunks(collection)")
    lean_conn.commit()

    count = int(lean_conn.execute("SELECT count(*) FROM chunks").fetchone()[0])
    if count != EXPECTED_TOTAL:
        raise RuntimeError(f"lean DB count {count} != {EXPECTED_TOTAL}")
    log(f"lean DB count verified: {count}")

    integrity_rows = lean_conn.execute("PRAGMA integrity_check").fetchall()
    integrity = [r[0] for r in integrity_rows]
    if integrity != ["ok"]:
        raise RuntimeError(f"integrity_check failed: {integrity[:5]}")
    log("integrity_check: ok")

    null_exprs = ", ".join(f"sum({c} IS NULL)" for c in LEAN_COLS)
    null_values = lean_conn.execute(f"SELECT {null_exprs} FROM chunks").fetchone()
    null_counts = {c: int(v) for c, v in zip(LEAN_COLS, null_values)}
    bad_key_nulls = {c: null_counts[c] for c in KEY_FIELDS if null_counts[c] != 0}
    if bad_key_nulls:
        raise RuntimeError(f"nulls in key fields: {bad_key_nulls}")
    empty_exprs = ", ".join(f"sum({c}='')" for c in EMPTY_CHECK_FIELDS)
    empty_values = lean_conn.execute(f"SELECT {empty_exprs} FROM chunks").fetchone()
    empty_counts = {c: int(v) for c, v in zip(EMPTY_CHECK_FIELDS, empty_values)}
    bad_empty = {c: v for c, v in empty_counts.items() if v != 0}
    if bad_empty:
        raise RuntimeError(f"empty key fields: {bad_empty}")
    log(f"null checks ok (key fields all 0; page_start={null_counts['page_start']}, page_end={null_counts['page_end']} allowed)")

    max_embed, max_base, min_embed = lean_conn.execute(
        "SELECT max(embedding_token_count), max(token_count), min(embedding_token_count) FROM chunks"
    ).fetchone()
    max_embed = int(max_embed)
    max_base = int(max_base)
    if max_embed > MAX_EMBED_TOKENS:
        raise RuntimeError(f"max embedding_token_count {max_embed} > {MAX_EMBED_TOKENS}")
    log(f"token maxima: max_embedding_token_count={max_embed}, max_base_token_count={max_base}, min_embedding_token_count={min_embed}")

    per_collection = {
        str(row[0]): int(row[1])
        for row in lean_conn.execute("SELECT collection, count(*) FROM chunks GROUP BY collection ORDER BY count(*) DESC")
    }
    if sum(per_collection.values()) != count:
        raise RuntimeError("per-collection counts do not sum to total")
    log(f"per-collection counts: {per_collection}")

    lean_samples = [
        dict(row) for row in lean_conn.execute(
            """SELECT chunk_id, book_id, collection, chunk_index, token_count, embedding_token_count,
                      char_count, heading, unit_type, content_class, substr(text, 1, 160) AS text_preview
               FROM chunks ORDER BY rowid LIMIT 3"""
        )
    ]

    lean_conn.close()

    if not FINAL_GZ.exists():
        combine_part_gz()
    else:
        log(f"final gz already exists: {FINAL_GZ} ({FINAL_GZ.stat().st_size} bytes)")

    gz_verification = verify_final_gz(FINAL_GZ)
    if gz_verification["lines"] != EXPECTED_TOTAL:
        raise RuntimeError(f"final gz lines {gz_verification['lines']} != {EXPECTED_TOTAL}")
    if gz_verification["unique_chunk_ids"] != EXPECTED_TOTAL:
        raise RuntimeError(f"final gz unique chunk_ids {gz_verification['unique_chunk_ids']} != {EXPECTED_TOTAL}")
    if gz_verification["max_token_count"] > MAX_EMBED_TOKENS:
        raise RuntimeError("final gz max token count exceeds limit")
    if gz_verification["max_token_count"] != max_embed:
        raise RuntimeError("gz max token count != lean DB max token count")

    for i in range(PARTS):
        p = part_gz_path(i)
        if p.exists():
            size = p.stat().st_size
            p.unlink()
            log(f"deleted part gz {p.name} ({size} bytes)")

    df_output = df_h("final")
    disk_free = shutil.disk_usage(DATA).free
    lean_size = LEAN_DB.stat().st_size
    gz_size = FINAL_GZ.stat().st_size

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "variant": VARIANT,
        "total_rows": count,
        "source_part_counts": {f"part{i}": EXPECTED_PART_COUNTS[i] for i in range(PARTS)},
        "part_results": state.get("completed", {}),
        "per_collection_counts": per_collection,
        "max_token_count": max_embed,
        "max_base_token_count": max_base,
        "min_embedding_token_count": int(min_embed),
        "max_token_limit": MAX_EMBED_TOKENS,
        "max_token_limit_ok": max_embed <= MAX_EMBED_TOKENS,
        "sizes": {
            "lean_db_bytes": lean_size,
            "lean_db_human": human_size(lean_size),
            "approved_fc450_jsonl_gz_bytes": gz_size,
            "approved_fc450_jsonl_gz_human": human_size(gz_size),
            "combined_bytes": lean_size + gz_size,
            "combined_human": human_size(lean_size + gz_size),
        },
        "disk_free_bytes": disk_free,
        "disk_free_human": human_size(disk_free),
        "df_h": df_output,
        "verification": {
            "lean_count": count,
            "integrity_check": "ok",
            "gz_lines": gz_verification["lines"],
            "gz_unique_chunk_ids": gz_verification["unique_chunk_ids"],
            "gz_all_lines_valid_json": True,
            "gz_max_token_count": gz_verification["max_token_count"],
            "gz_min_token_count": gz_verification["min_token_count"],
            "max_token_count_le_510": max_embed <= MAX_EMBED_TOKENS,
            "key_field_nulls": {c: null_counts[c] for c in KEY_FIELDS},
            "all_field_nulls": null_counts,
            "empty_key_field_counts": empty_counts,
            "part_gz_deleted": all(not part_gz_path(i).exists() for i in range(PARTS)),
        },
        "samples": {
            "lean_chunks": lean_samples,
            "embed_inputs": gz_verification["samples"],
        },
        "created_files": [
            str(LEAN_DB),
            str(FINAL_GZ),
            str(REPORT_PATH),
        ],
    }
    tmp_report = REPORT_PATH.with_suffix(REPORT_PATH.suffix + ".tmp")
    tmp_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_report, REPORT_PATH)
    log(f"report written: {REPORT_PATH} ({REPORT_PATH.stat().st_size} bytes)")

    if STATE_PATH.exists():
        STATE_PATH.unlink()
        log(f"removed state file {STATE_PATH}")

    log(f"FINAL lean_db={lean_size} bytes ({human_size(lean_size)}), "
        f"gz={gz_size} bytes ({human_size(gz_size)}), "
        f"disk_free={disk_free} bytes ({human_size(disk_free)})")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    state = load_state()
    state_path_existed = STATE_PATH.exists()
    lean_exists = LEAN_DB.exists()
    if lean_exists and not state_path_existed:
        raise SystemExit(f"{LEAN_DB} exists without state file {STATE_PATH}; remove it to start fresh")
    if not lean_exists and state_path_existed:
        raise SystemExit(f"state file {STATE_PATH} exists but {LEAN_DB} is missing")

    titles, collections = load_main_metadata()
    tok = load_tokenizer()

    if lean_exists:
        lean_conn = sqlite3.connect(LEAN_DB)
        lean_conn.row_factory = sqlite3.Row
        lean_conn.execute("PRAGMA journal_mode=DELETE")
        lean_conn.execute("PRAGMA synchronous=NORMAL")
        lean_conn.execute("PRAGMA cache_size=-131072")
        lean_conn.execute("PRAGMA temp_store=MEMORY")
        lean_count = int(lean_conn.execute("SELECT count(*) FROM chunks").fetchone()[0])
        ip = state.get("in_progress")
        if ip:
            before = int(ip["lean_count_before"])
            log(f"resuming: cleaning partial part{ip['part']} lean rows (before={before}, current={lean_count})")
            if lean_count < before:
                raise RuntimeError("lean count below in-progress watermark")
            if lean_count > before:
                lean_conn.execute("DELETE FROM chunks WHERE rowid > ?", (before,))
                lean_conn.commit()
            lean_count = int(lean_conn.execute("SELECT count(*) FROM chunks").fetchone()[0])
            if lean_count != before:
                raise RuntimeError(f"cleanup left {lean_count} rows, expected {before}")
            state["in_progress"] = None
            save_state(state)
        log(f"resuming: lean_count={lean_count}, completed_parts={sorted(state['completed'].keys())}")
    else:
        lean_conn = create_lean_db(LEAN_DB)
        lean_count = 0
        save_state(state)
        log(f"created new lean DB {LEAN_DB}")

    for i in range(PARTS):
        key = str(i)
        pdb = part_db_path(i)
        pgz = part_gz_path(i)
        if key in state["completed"]:
            rec = state["completed"][key]
            log(f"part{i}: already completed (rows={rec['rows']}, lean_after={rec['lean_count_after']})")
            if pdb.exists():
                log(f"part{i}: finalizing leftover part DB after committed completion")
                delete_part_db(pdb)
                df_h(f"part{i} cleanup")
            continue
        if not pdb.exists():
            raise RuntimeError(f"missing part DB {pdb} and part not marked completed")
        expected = EXPECTED_PART_COUNTS[i]
        state["in_progress"] = {"part": i, "lean_count_before": lean_count}
        save_state(state)

        log(f"=== part{i}: start (lean_count={lean_count}, part_size={human_size(pdb.stat().st_size)}) ===")
        part_conn = sqlite3.connect(pdb)
        part_conn.row_factory = sqlite3.Row
        part_conn.execute("PRAGMA cache_size=-131072")
        part_conn.execute("PRAGMA temp_store=MEMORY")
        part_conn.execute("PRAGMA synchronous=NORMAL")
        maybe_add_part_columns(part_conn)

        part_total = int(part_conn.execute("SELECT count(*) FROM chunks WHERE variant=?", (VARIANT,)).fetchone()[0])
        all_total = int(part_conn.execute("SELECT count(*) FROM chunks").fetchone()[0])
        if part_total != expected or all_total != expected:
            raise RuntimeError(f"part{i} counts mismatch: variant={part_total}, all={all_total}, expected={expected}")
        log(f"part{i}: rows={part_total}")

        cache = build_prefix_cache(part_conn, titles, tok)
        updated, max_total, max_pref = apply_prefixes(part_conn, cache)
        if updated != part_total:
            raise RuntimeError(f"part{i} updated {updated} != {part_total}")
        del cache

        written, export_max = export_part_gz(part_conn, collections, pgz)
        if written != part_total:
            raise RuntimeError(f"part{i} exported {written} != {part_total}")
        if export_max != max_total:
            raise RuntimeError(f"part{i} export max {export_max} != update max {max_total}")

        before = lean_count
        inserted = insert_lean(lean_conn, part_conn, collections)
        if inserted != part_total:
            raise RuntimeError(f"part{i} inserted {inserted} != {part_total}")
        lean_conn.commit()
        after = int(lean_conn.execute("SELECT count(*) FROM chunks").fetchone()[0])
        if after != before + part_total:
            raise RuntimeError(f"part{i} lean count {after} != {before + part_total}")
        lean_count = after

        gz_lines = count_gz_lines(pgz)
        if gz_lines != part_total:
            raise RuntimeError(f"part{i} gz lines {gz_lines} != {part_total}")
        gz_bytes = pgz.stat().st_size
        log(f"part{i}: verified gz lines={gz_lines}, gz_bytes={gz_bytes}, lean_count={lean_count}")

        part_db_bytes = pdb.stat().st_size
        part_conn.close()

        state["completed"][key] = {
            "rows": part_total,
            "lean_count_before": before,
            "lean_count_after": after,
            "gz_lines": gz_lines,
            "gz_bytes": gz_bytes,
            "max_embedding_token_count": max_total,
            "max_prefix_tokens": max_pref,
            "part_db_bytes": part_db_bytes,
        }
        state["in_progress"] = None
        save_state(state)

        delete_part_db(pdb)
        df_h(f"part{i} done")
        log(f"part{i}: done rows={part_total}, lean_count={lean_count}, gz_lines={gz_lines}, gz_bytes={gz_bytes}")

    if len(state["completed"]) != PARTS:
        raise RuntimeError(f"not all parts completed: {sorted(state['completed'].keys())}")
    log("=== FINISH: building indexes, verifying, combining gz, writing report ===")
    finish(lean_conn, titles, state)


if __name__ == "__main__":
    main()
