"""Agent-facing tools over the curated Shamela4 corpus."""

from __future__ import annotations

from typing import Any

from .retrieve import CollectionName, retrieval
from .schemas import QuranId, SearchRequest

# The HTTP route caps top_k at 100; the model gets a lower ceiling: 50 hits at
# ~200 chars of preview each is already a large tool result.
MAX_TOP_K = 50
PREVIEW_CHARS = 200

_DISPLAY_FIELDS = {
    "quran": ("surah", "surah_number", "ayah_number"),
    "hadith": ("book_name", "author", "category_name", "unit_type"),
    "athar": ("book_name", "author", "category_name", "unit_type"),
    "tafsir": ("book_name", "author", "category_name", "unit_type"),
    "hadith_studies": ("book_name", "author", "category_name", "unit_type"),
    "books": ("book_name", "author", "category_name", "book_type_label"),
}


def _compact(collection: CollectionName, point: dict[str, Any]) -> dict[str, Any]:
    payload = point.get("payload") or {}
    text = payload.get("text") or ""
    ids = payload.get("ids") or payload.get("chunk_id")

    row: dict[str, Any] = {
        "collection": collection,
        "ids": ids,
        "score": round(float(point.get("score") or 0.0), 4),
        "preview": text[:PREVIEW_CHARS] + ("…" if len(text) > PREVIEW_CHARS else ""),
    }
    for field in _DISPLAY_FIELDS[collection]:
        value = payload.get(field)
        if value not in (None, ""):
            row[field] = value
    return row


async def search(
    collection: CollectionName,
    query_text: str,
    top_k: int = 10,
    filters: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Search one collection in the curated Shamela4 corpus (hybrid dense+BM25 RRF).

    `query_text` must be Arabic. Pick the narrowest relevant collection:
    quran (verses only), hadith (hadith texts), athar (sayings of the Salaf),
    tafsir (Quran exegesis), hadith_studies (hadith commentaries/sciences),
    books (aqeedah, fiqh, usul, language, history, biographies, adab...).

    `top_k` is capped at 50. Results are compact: `ids` (use it with
    `get_chunk` for the full text), `score`, a 200-character `preview`, and
    labels. `filters` keys: quran accepts surah_number, surah, ayah_number;
    all other collections accept book_id, author, category, book_type_label,
    has_footnotes. Text filters take a str or list[str]; numeric filters take an
    int, list[int], or range {eq,lt,gt,lte,gte}. Use `find_book` to get the
    exact book title before filtering by author/book metadata when unsure.
    """
    try:
        request = SearchRequest(
            collection=collection,
            query_text=query_text,
            top_k=min(top_k, MAX_TOP_K),
            filters=filters,
        )
        points = await retrieval.retrieve(
            collection=request.collection,
            query_text=request.query_text,
            top_k=request.top_k,
            filters=request.filters,
        )
    except Exception as exc:
        return [{"error": f"{type(exc).__name__}: {exc}"}]
    return [_compact(collection, point) for point in points]


def get_chunk(collection: CollectionName, ids: str) -> dict[str, Any]:
    """Read the complete record of one search hit by its `ids` value.

    Use when the 200-character preview is not enough for quoting or analysis.
    Works for every collection; for quran the id is surah:ayah (e.g. 2:255),
    for the other collections it is the chunk id returned by `search`.
    """
    return retrieval.by_id(collection, ids)


def get_quran(req: QuranId) -> dict[str, Any]:
    """Get one Quran verse by its surah:ayah id (e.g. 2:255)."""
    return retrieval.by_id("quran", req.ids)


def find_book(
    name: str,
    collection: CollectionName | None = None,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Find approved books whose title fuzzy-matches `name`.

    Call this before filtering a search by book or when the user names a book
    loosely (e.g. "شرح الطحاوية", "منهاج السنة"). Returns exact titles with
    book_id, collection, author and a 0-100 score, best first. Empty means the
    book is not in the curated corpus. Optionally restrict to one collection
    (hadith, athar, tafsir, hadith_studies, books).
    """
    return retrieval.find_books(name, collection=collection, limit=limit)


def find_category(name: str, limit: int = 8) -> list[dict[str, Any]]:
    """Find exact category names for the `category` search filter.

    Returns [{"title": "العقيدة", "score": 100.0}, ...], best first.
    """
    return retrieval.find_categories(name, limit=limit)
