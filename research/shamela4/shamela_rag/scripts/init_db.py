import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ARTIFACTS, CATEGORY_EN, DATA, DB_PATH, PILOT_IDS, category_family,
                    connect, load_books_index)


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS books (
    book_id INTEGER PRIMARY KEY,
    shamela_id INTEGER,
    title_ar TEXT NOT NULL,
    category_id INTEGER,
    category_name_ar TEXT,
    category_name_en TEXT,
    content_family TEXT,
    book_type INTEGER,
    book_type_label TEXT,
    main_author_name_ar TEXT,
    main_author_death_hijri INTEGER,
    main_author_death_raw INTEGER,
    main_author_death_text TEXT,
    has_multi_part INTEGER,
    volume_count_observed INTEGER,
    group_id INTEGER,
    parent_id INTEGER,
    page_count INTEGER,
    toc_count INTEGER,
    pages_bytes INTEGER,
    directory TEXT,
    is_pilot INTEGER NOT NULL DEFAULT 0,
    proposed_class TEXT,
    curation_status TEXT NOT NULL DEFAULT 'needs_review',
    final_class TEXT,
    reviewed_by TEXT,
    reviewed_at TEXT
);

CREATE TABLE IF NOT EXISTS parents (
    parent_id TEXT PRIMARY KEY,
    book_id INTEGER NOT NULL REFERENCES books(book_id),
    page_start INTEGER,
    page_end INTEGER,
    shamela_page_start INTEGER,
    shamela_page_end INTEGER,
    heading TEXT,
    heading_path TEXT,
    text TEXT,
    token_count INTEGER,
    content_class TEXT,
    pipeline_version TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    variant TEXT NOT NULL,
    book_id INTEGER NOT NULL REFERENCES books(book_id),
    chunk_index INTEGER NOT NULL,
    parent_id TEXT,
    text TEXT NOT NULL,
    embed_text TEXT NOT NULL,
    lexical_text TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    char_count INTEGER NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    shamela_page_start INTEGER,
    shamela_page_end INTEGER,
    parts TEXT,
    heading TEXT,
    heading_path TEXT,
    unit_type TEXT NOT NULL DEFAULT 'section',
    has_footnotes INTEGER NOT NULL DEFAULT 0,
    content_class TEXT,
    pipeline_version TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_book_variant ON chunks(book_id, variant);
CREATE INDEX IF NOT EXISTS idx_chunks_variant ON chunks(variant);

CREATE TABLE IF NOT EXISTS pilot_classification (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    book_id INTEGER NOT NULL REFERENCES books(book_id),
    sample_index INTEGER NOT NULL,
    page_refs TEXT,
    primary_kind TEXT,
    primary_confidence REAL,
    primary_probabilities TEXT,
    fields_json TEXT,
    usage_json TEXT,
    model TEXT,
    state_hash TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(book_id, sample_index, model)
);

CREATE TABLE IF NOT EXISTS eval_queries (
    query_id TEXT PRIMARY KEY,
    query_ar TEXT NOT NULL,
    query_norm TEXT NOT NULL,
    expected_book_id INTEGER,
    expected_chunk_id TEXT,
    expected_page INTEGER,
    bucket TEXT,
    notes TEXT,
    status TEXT DEFAULT 'draft',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    conn = connect()
    conn.executescript(SCHEMA)
    books = load_books_index()
    pilot = set(PILOT_IDS)
    inserted = 0
    for b in books:
        cid = int(b["category_id"])
        raw_death = b.get("death")
        death = int(raw_death) if raw_death is not None else None
        death_norm = death if death is not None and 0 < death < 1500 else None
        conn.execute(
            """
            INSERT INTO books (book_id, shamela_id, title_ar, category_id, category_name_ar,
                category_name_en, content_family, book_type, book_type_label,
                main_author_name_ar, main_author_death_hijri, main_author_death_raw,
                main_author_death_text, has_multi_part, volume_count_observed, group_id,
                parent_id, page_count, toc_count, pages_bytes, directory, is_pilot)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(book_id) DO UPDATE SET
                is_pilot=excluded.is_pilot,
                page_count=excluded.page_count,
                toc_count=excluded.toc_count,
                pages_bytes=excluded.pages_bytes
            """,
            (
                b["book_id"], b["shamela_id"], b["title"], cid, b["category_name"],
                CATEGORY_EN.get(cid, b["category_name"]), category_family(cid),
                b["book_type"], b["book_type_label"], b["author"],
                death_norm, death,
                (str(death) if death_norm is not None else None),
                int(b["multi"]), int(b["vols"]), b["group_id"], b["parent_id"],
                b["page_count"], b["toc_count"], b["pages_bytes"], b["dir"],
                1 if b["book_id"] in pilot else 0,
            ),
        )
        inserted += 1
    missing = pilot - {r["book_id"] for r in conn.execute("SELECT book_id FROM books WHERE is_pilot=1")}
    conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES ('schema_version','pilot_v1')")
    conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES ('pilot_ids',?)", (",".join(map(str, sorted(pilot))),))
    conn.commit()
    print(f"books loaded: {inserted}; pilot: {conn.execute('SELECT count(*) FROM books WHERE is_pilot=1').fetchone()[0]}; missing pilot ids: {missing}")
    conn.close()


if __name__ == "__main__":
    main()
