"""SQLite text/book store checks on a tiny temporary database."""

import sqlite3

from retrieval.store import ChunkStore


def _make_db(tmp_path):
    main = sqlite3.connect(tmp_path / "shamela_pilot.sqlite")
    main.executescript(
        """
        CREATE TABLE approved_books(
            book_id INTEGER PRIMARY KEY, title_ar TEXT, main_author_id INTEGER,
            author TEXT, tier TEXT, category_id INTEGER, category_name_ar TEXT,
            book_type_label TEXT, page_count INTEGER, pages_bytes INTEGER,
            collection TEXT, content_class TEXT, notes TEXT
        );
        CREATE TABLE author_allowlist(
            author_id INTEGER PRIMARY KEY, name TEXT, death INTEGER,
            tier TEXT, source TEXT, notes TEXT, approved INTEGER DEFAULT 1
        );
        """
    )
    main.executemany(
        "INSERT INTO author_allowlist(author_id,name,death) VALUES(?,?,?)",
        [(1, "ابن تيمية", 728), (2, "معاصر", 99999)],
    )
    main.executemany(
        "INSERT INTO approved_books VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (10, "مجموع الفتاوى", 1, "ابن تيمية", "approved_seed", 1, "العقيدة", "كتاب", 1, 1, "books", "aqeedah", ""),
            (11, "شرح العقيدة الطحاوية - ط الرسالة", 1, "ابن تيمية", "approved_seed", 1, "العقيدة", "كتاب", 1, 1, "books", "aqeedah", ""),
            (20, "صحيح البخاري", 2, "البخاري", "approved_seed", 6, "كتب السنة", "كتاب", 1, 1, "hadith", "hadith_collection", ""),
        ],
    )
    main.commit()
    main.close()

    chunks = sqlite3.connect(tmp_path / "fc450_chunks.sqlite")
    chunks.execute(
        """
        CREATE TABLE chunks(
            chunk_id TEXT PRIMARY KEY, book_id INTEGER, collection TEXT,
            chunk_index INTEGER, text TEXT, token_count INTEGER,
            embedding_token_count INTEGER, char_count INTEGER,
            page_start INTEGER, page_end INTEGER,
            shamela_page_start INTEGER, shamela_page_end INTEGER,
            heading TEXT, heading_path TEXT, unit_type TEXT,
            has_footnotes INTEGER, content_class TEXT, pipeline_version TEXT
        )
        """
    )
    chunks.executemany(
        "INSERT INTO chunks VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            ("10:fc450:00000", 10, "books", 0, "نص مجموع الفتاوى", 10, 12, 16, 5, 6, 5, 6,
             "باب", "باب", "section", 1, "aqeedah", "approved_fc450_v1"),
            ("20:fc450:00000", 20, "hadith", 0, "إنما الأعمال بالنيات", 4, 8, 20, 1, 1, 2, 2,
             "حديث ١ — بدء الوحي", "كتاب بدء الوحي", "hadith", 0, "hadith_collection", "approved_fc450_v1"),
        ],
    )
    chunks.commit()
    chunks.close()
    return ChunkStore(tmp_path)


def test_get_chunk_joins_book_metadata_and_text(tmp_path):
    store = _make_db(tmp_path)
    chunk = store.get_chunk("hadith", "20:fc450:00000")
    assert chunk["text"] == "إنما الأعمال بالنيات"
    assert chunk["book_name"] == "صحيح البخاري"
    assert chunk["author"] == "البخاري"
    assert chunk["category_name"] == "كتب السنة"
    assert chunk["ids"] == "20:fc450:00000"
    assert chunk["has_footnotes"] is False
    # 99999 (living/unknown) is exposed as null.
    assert chunk["author_death_hijri"] is None


def test_get_chunk_is_collection_scoped_and_not_found_returns_none(tmp_path):
    store = _make_db(tmp_path)
    assert store.get_chunk("books", "20:fc450:00000") is None
    assert store.get_chunk("hadith", "missing") is None


def test_get_by_book_returns_the_requested_chunk(tmp_path):
    store = _make_db(tmp_path)
    chunk = store.get_by_book("books", 10, 0)
    assert chunk["text"] == "نص مجموع الفتاوى"
    assert chunk["author_death_hijri"] == 728
    assert store.get_by_book("books", 10, 99) is None


def test_find_books_folds_teh_marbuta_and_returns_book_metadata(tmp_path):
    store = _make_db(tmp_path)
    rows = store.find_books("شرح العقيده الطحاويه")
    assert rows[0]["title"] == "شرح العقيدة الطحاوية - ط الرسالة"
    assert rows[0]["book_id"] == 11
    assert rows[0]["collection"] == "books"
    assert rows[0]["score"] == 100.0

    assert store.find_books("الطحاوية", collection="hadith") == []
    assert store.find_books("") == []


def test_find_categories(tmp_path):
    store = _make_db(tmp_path)
    rows = store.find_categories("عقيده")
    assert rows[0] == {"title": "العقيدة", "score": 100.0}
