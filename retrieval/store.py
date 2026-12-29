"""Read-only access to the curated Shamela corpus stored in SQLite.

Qdrant holds vectors and compact filter metadata only; the original chunk text
and book metadata live in two SQLite files under
`research/shamela4/shamela_rag/data/`:

- `fc450_chunks.sqlite`: chunk text + citation/page/heading metadata;
- `shamela_pilot.sqlite`: `approved_books` + `author_allowlist` metadata.

The databases are immutable after ingestion, so connections use SQLite URI
`mode=ro&immutable=1` and work from a read-only bind mount inside Docker.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import quote

from rapidfuzz import fuzz, process

from .normalize import fold_for_match

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "research" / "shamela4" / "shamela_rag" / "data"
FUZZY_CUTOFF = 80
CATEGORY_CUTOFF = 70

_CHUNK_COLUMNS = (
    "chunk_id, book_id, collection, chunk_index, text, token_count, "
    "embedding_token_count, char_count, page_start, page_end, "
    "shamela_page_start, shamela_page_end, heading, heading_path, unit_type, "
    "has_footnotes, content_class, pipeline_version"
)


def data_dir() -> Path:
    return Path(os.environ.get("SHAMELA_DATA_DIR", str(DEFAULT_DATA_DIR)))


def chunks_db_path() -> Path:
    explicit = os.environ.get("SHAMELA_CHUNKS_DB")
    return Path(explicit) if explicit else data_dir() / "fc450_chunks.sqlite"


def main_db_path() -> Path:
    explicit = os.environ.get("SHAMELA_MAIN_DB")
    return Path(explicit) if explicit else data_dir() / "shamela_pilot.sqlite"


def _connect(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise FileNotFoundError(f"Shamela SQLite database not found: {path}")
    uri = f"file:{quote(path.resolve().as_posix())}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _death(value: Any) -> int | None:
    if value is None:
        return None
    try:
        death = int(value)
    except (TypeError, ValueError):
        return None
    return death if 0 <= death < 99999 else None


class ChunkStore:
    """Loads chunk text + approved book metadata lazily."""

    def __init__(self, data_dir_override: str | Path | None = None) -> None:
        self._data_dir = Path(data_dir_override) if data_dir_override else data_dir()
        self._books: dict[int, dict[str, Any]] | None = None

    def _chunks_path(self) -> Path:
        if self._data_dir != DEFAULT_DATA_DIR:
            return self._data_dir / "fc450_chunks.sqlite"
        return chunks_db_path()

    def _main_path(self) -> Path:
        if self._data_dir != DEFAULT_DATA_DIR:
            return self._data_dir / "shamela_pilot.sqlite"
        return main_db_path()

    def _load_books(self) -> dict[int, dict[str, Any]]:
        if self._books is not None:
            return self._books
        conn = _connect(self._main_path())
        try:
            rows = conn.execute(
                """
                SELECT b.book_id, b.title_ar, b.author, b.category_name_ar,
                       b.book_type_label, b.collection, b.content_class,
                       a.death AS author_death
                FROM approved_books b
                LEFT JOIN author_allowlist a ON a.author_id = b.main_author_id
                """
            ).fetchall()
        finally:
            conn.close()
        books: dict[int, dict[str, Any]] = {}
        for r in rows:
            books[int(r["book_id"])] = {
                "book_id": int(r["book_id"]),
                "title": r["title_ar"] or "",
                "author": r["author"] or "",
                "category": r["category_name_ar"] or "",
                "book_type_label": r["book_type_label"] or "",
                "collection": r["collection"] or "",
                "content_class": r["content_class"],
                "author_death_hijri": _death(r["author_death"]),
            }
        self._books = books
        return books

    def _row_to_payload(self, row: sqlite3.Row, book: dict[str, Any] | None = None) -> dict[str, Any]:
        if book is None:
            book = self._load_books().get(int(row["book_id"]), {})
        collection = row["collection"]
        chunk_id = row["chunk_id"]
        page = row["shamela_page_start"] or row["page_start"]
        source = (
            f"https://shamela.ws/book/{int(row['book_id'])}"
            + (f"/{int(page)}" if page is not None else "")
        )
        return {
            "chunk_id": chunk_id,
            "ids": chunk_id,
            "book_id": int(row["book_id"]),
            "book_name": book.get("title", ""),
            "book_title": book.get("title", ""),
            "author": book.get("author", ""),
            "author_death_hijri": book.get("author_death_hijri"),
            "category_name": book.get("category", ""),
            "category": book.get("category", ""),
            "book_type_label": book.get("book_type_label", ""),
            "collection": collection,
            "content_class": row["content_class"] or book.get("content_class"),
            "chunk_index": int(row["chunk_index"]),
            "unit_type": row["unit_type"],
            "heading": row["heading"] or "",
            "heading_path": row["heading_path"] or "",
            "page_start": row["page_start"],
            "page_end": row["page_end"],
            "shamela_page_start": row["shamela_page_start"],
            "shamela_page_end": row["shamela_page_end"],
            "token_count": int(row["token_count"]),
            "char_count": int(row["char_count"]),
            "has_footnotes": bool(row["has_footnotes"]),
            "source": source,
            "text": row["text"],
        }

    def get_chunk(self, collection: str, chunk_id: str) -> dict[str, Any] | None:
        conn = _connect(self._chunks_path())
        try:
            row = conn.execute(
                f"SELECT {_CHUNK_COLUMNS} FROM chunks "
                "WHERE chunk_id = ? AND collection = ? LIMIT 1",
                (chunk_id, collection),
            ).fetchone()
        finally:
            conn.close()
        return self._row_to_payload(row) if row is not None else None

    def get_chunk_any(self, chunk_id: str) -> dict[str, Any] | None:
        """Look a chunk up by its unique id without knowing its collection."""
        conn = _connect(self._chunks_path())
        try:
            row = conn.execute(
                f"SELECT {_CHUNK_COLUMNS} FROM chunks WHERE chunk_id = ? LIMIT 1",
                (chunk_id,),
            ).fetchone()
        finally:
            conn.close()
        return self._row_to_payload(row) if row is not None else None

    def get_by_book(self, collection: str, book_id: int, chunk_index: int) -> dict[str, Any] | None:
        conn = _connect(self._chunks_path())
        try:
            row = conn.execute(
                f"SELECT {_CHUNK_COLUMNS} FROM chunks "
                "WHERE collection = ? AND book_id = ? AND chunk_index = ? "
                "ORDER BY chunk_id LIMIT 1",
                (collection, int(book_id), int(chunk_index)),
            ).fetchone()
        finally:
            conn.close()
        return self._row_to_payload(row) if row is not None else None

    def all_books(self, collection: str | None = None) -> list[dict[str, Any]]:
        books = list(self._load_books().values())
        if collection is not None:
            books = [b for b in books if b["collection"] == collection]
        return books

    def categories(self) -> list[str]:
        return sorted({b["category"] for b in self._load_books().values() if b["category"]})

    def find_books(
        self, name: str, collection: str | None = None, limit: int = 5
    ) -> list[dict[str, Any]]:
        """Fuzzy title lookup over approved_books; returns best matches first."""
        if not name.strip():
            return []
        books = self.all_books(collection)
        if not books:
            return []
        normalized = [fold_for_match(b["title"]) for b in books]
        matches = process.extract(
            fold_for_match(name),
            normalized,
            scorer=fuzz.token_set_ratio,
            limit=limit,
            score_cutoff=FUZZY_CUTOFF,
        )
        out: list[dict[str, Any]] = []
        for _choice, score, index in matches:
            b = books[index]
            out.append(
                {
                    "title": b["title"],
                    "book_id": b["book_id"],
                    "collection": b["collection"],
                    "author": b["author"],
                    "score": round(float(score), 1),
                }
            )
        return out

    def find_categories(self, name: str, limit: int = 8) -> list[dict[str, Any]]:
        if not name.strip():
            return []
        names = self.categories()
        if not names:
            return []
        normalized = [fold_for_match(n) for n in names]
        matches = process.extract(
            fold_for_match(name),
            normalized,
            scorer=fuzz.partial_ratio,
            limit=limit,
            score_cutoff=CATEGORY_CUTOFF,
        )
        return [
            {"title": names[index], "score": round(float(score), 1)}
            for _choice, score, index in matches
        ]
