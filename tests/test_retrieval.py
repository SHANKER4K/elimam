"""Checks for the retrieval package that need no Qdrant, no TEI, no model.

The point of the class refactor was that importing it must be free: with the old
`search.py`, `import search` connected to Qdrant and loaded fastembed BM25, so
every one of these assertions was unreachable without the full stack running.
"""

import asyncio
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import search as search_api
from retrieval import Retrieval, get_books_books, get_books_sunnah, tools
from retrieval.schemas import HadithFilters, HadithId, QuranFilters, QuranId, QuranSearchRequest, TafsirId


def test_constructing_and_filtering_creates_no_clients():
    r = Retrieval(url="http://127.0.0.1:1")

    # cached_property only fills these on first real use.
    assert "client" not in r.__dict__
    assert "sparse_model" not in r.__dict__
    assert "embedding_client" not in r.__dict__
    assert "reranker_client" not in r.__dict__

    # ...and the pure part of the pipeline still works.
    assert r.preprocess("بِسْمِ اللَّهِ") == "بسم الله"
    # Quranic marks + superscript alef + alef wasla, as pyarabic handles them.
    assert r.preprocess("الرَّحْمَٰنِ") == "الرحمن"
    assert r.preprocess("ٱلْحَمْدُ") == "الحمد"


def test_build_filter_maps_every_value_shape():
    assert Retrieval.build_filter(None) is None
    assert Retrieval.build_filter(QuranFilters()) is None

    any_filter = Retrieval.build_filter(QuranFilters(surah_number=[1, 2]))
    assert any_filter.must[0].key == "surah_number"
    assert any_filter.must[0].match.any == [1, 2]

    value_filter = Retrieval.build_filter(HadithFilters(book="bukhari"))
    assert value_filter.must[0].match.value == "bukhari"

    range_filter = Retrieval.build_filter(QuranFilters(surah_number={"gte": 5}))
    assert range_filter.must[0].range.gte == 5

    eq_filter = Retrieval.build_filter(QuranFilters(surah_number={"eq": 7}))
    assert eq_filter.must[0].match.value == 7


def test_book_lists_are_fresh_copies():
    first, second = get_books_books(), get_books_books()
    assert first and first == second and first is not second

    first.pop()
    assert len(get_books_books()) == len(second)

    assert get_books_sunnah()


def test_typo_filters_are_rejected_by_the_request_model():
    # The single flat `search` tool relies on this to validate a raw dict.
    request = QuranSearchRequest(
        collection="quran", query_text="الرحمن", filters={"surah_number": [1, 2]}
    )
    assert request.filters.surah_number == [1, 2]

    try:
        QuranSearchRequest(
            collection="quran", query_text="الرحمن", filters={"surah": [1]}
        )
    except ValueError:
        pass
    else:
        raise AssertionError("a non-text surah filter must not validate")


class _FakeResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


class _FakeReranker:
    """Scores a text by its length and records every batch it saw."""

    def __init__(self):
        self.batches = []

    async def post(self, url, json, timeout=None):
        self.batches.append(json["texts"])
        return _FakeResponse(
            [{"index": i, "score": float(len(t))} for i, t in enumerate(json["texts"])]
        )


def test_rerank_batches_and_maps_indices_back():
    # 40 candidates at 16 per batch = 3 TEI calls; the index offset is the part
    # that silently breaks (every point must keep its own score).
    points = [{"id": i, "payload": {"text": "ن" * (i + 1)}} for i in range(40)]
    r = Retrieval(
        url="http://127.0.0.1:1", rerank_batch_size=16, jev_api_key=""
    )  # jev_api_key="": a filled-in .env must not route this test through Jev
    fake = _FakeReranker()
    r.__dict__["reranker_client"] = fake

    top = asyncio.run(r.rerank("الرحمن", points, top_k=5))

    assert [len(b) for b in fake.batches] == [16, 16, 8]
    assert len(top) == 5
    assert [p["reranker_score"] for p in top] == [40.0, 39.0, 38.0, 37.0, 36.0]
    assert all("reranker_score" in p for p in points), "a batch went unscored"


def test_retrieve_dispatches_on_mode():
    r = Retrieval(url="http://127.0.0.1:1")
    calls = []

    async def fake_points(collection, query_text, limit, query_filter):
        calls.append(collection)
        return []

    for mode in ("dense", "sparse", "hybrid"):
        r.__dict__[f"_{mode}_points"] = fake_points
        assert asyncio.run(
            r.retrieve(collection="quran", query_text="الرحمن", mode=mode)
        ) == []

    assert calls == ["quran", "quran", "quran"]


def test_retrieve_without_rerank_keeps_bm25_order():
    r = Retrieval(url="http://127.0.0.1:1")
    limits = []

    async def fake_points(collection, query_text, limit, query_filter):
        limits.append(limit)
        return [{"id": 1}, {"id": 2}]

    async def no_rerank(*args):
        raise AssertionError("reranker was called")

    r.__dict__["_sparse_points"] = fake_points
    r.__dict__["rerank"] = no_rerank

    top = asyncio.run(
        r.retrieve(
            collection="quran", query_text="الرحمن", top_k=8, mode="sparse", rerank=False
        )
    )
    assert top == [{"id": 1}, {"id": 2}]
    assert limits == [8], "without a rerank there is no pool to over-fetch"


def test_sparse_endpoint_passes_the_rerank_flag(monkeypatch):
    seen = []

    async def fake_retrieve(**kwargs):
        seen.append((kwargs["mode"], kwargs["rerank"]))
        return []

    monkeypatch.setattr(search_api, "retrieval", SimpleNamespace(retrieve=fake_retrieve))
    app = FastAPI()
    app.include_router(search_api.router)
    client = TestClient(app)
    body = {"collection": "quran", "query_text": "الرحمن"}
    for url in ("/search/sparse_search?rerank=false", "/search/sparse_search"):
        assert client.post(url, json=body).status_code == 200

    assert seen == [("sparse", False), ("sparse", True)]


def test_search_tool_clamps_top_k(monkeypatch):
    seen = {}

    async def fake_retrieve(**kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(tools, "retrieval", SimpleNamespace(retrieve=fake_retrieve))
    asyncio.run(tools.search("quran", "الرحمن", top_k=5000))

    assert seen["top_k"] == tools.MAX_TOP_K


def test_by_hadith_filters_on_book_and_number_not_ids():
    # The hadith collection payload has no `ids` field (only quran/tafsir/
    # books/sunnah carry one), so looking a hadith up by `ids` can never match.
    seen = {}

    class _FakeClient:
        def scroll(self, collection_name, scroll_filter, with_vectors=False):
            seen["collection"] = collection_name
            seen["must"] = scroll_filter.must
            return [
                SimpleNamespace(
                    payload={"book": "bukhari", "hadith_number": 1.0, "text": "t"}
                )
            ], None

    r = Retrieval(url="http://127.0.0.1:1")
    r.__dict__["client"] = _FakeClient()
    out = r.by_hadith("bukhari", 1)

    assert seen["collection"] == "hadith"
    book, number = seen["must"]
    assert book.key == "book" and book.match.value == "bukhari"
    assert number.key == "hadith_number"
    assert number.range.gte == number.range.lte == 1
    assert out["ids"] == "bukhari:1.0", "the citation id convention is book:number"
    assert out["text"] == "t"


def test_every_get_tool_wires_the_right_lookup(monkeypatch):
    seen = []
    fake = SimpleNamespace(
        by_id=lambda collection, key: seen.append((collection, key)) or {"collection": collection},
        by_hadith=lambda book, number: seen.append(("hadith", f"{book}:{float(number)}")) or {"collection": "hadith"},
        by_book=lambda collection, book_id, chunk: seen.append((collection, f"{book_id}:{chunk}")) or {"collection": collection},
    )
    monkeypatch.setattr(tools, "retrieval", fake)

    tools.get_quran(QuranId(ids="1:1"))
    tools.get_tafsir(TafsirId(book="saadi", ids="1:1"))
    tools.get_book(2, 3)
    tools.get_sunnah(5, 6)
    tools.get_hadith(HadithId(book="bukhari", hadith_number=1))

    assert seen == [
        ("quran", "1:1"),
        ("tafsir", "saadi:1:1"),
        ("books", "2:3"),
        ("sunnah", "5:6"),
        ("hadith", "bukhari:1.0"),
    ]


def test_compact_hit_drops_the_full_text():
    point = {
        "id": 1,
        "reranker_score": 0.87,
        "payload": {
            "ids": "2:255",
            "text": "ا" * 900,
            "surah": "البقرة",
            "ayah_number": 255,
            "headers_tree": {"nested": True},
        },
    }

    row = tools._compact("quran", point)

    assert row["ids"] == "2:255"
    assert row["score"] == 0.87
    assert row["surah"] == "البقرة"
    assert row["preview"].endswith("…")
    assert len(row["preview"]) == tools.PREVIEW_CHARS + 1
    # full text and bulk payload never leave the server
    assert "text" not in row and "headers_tree" not in row


def test_compact_builds_the_missing_hadith_ids():
    payload = {"book": "bukhari", "hadith_number": 1.0, "text": "نص"}

    assert tools._compact("hadith", {"payload": payload})["ids"] == "bukhari:1.0"
    assert tools._compact("quran", {"payload": payload})["ids"] is None


def test_compact_keeps_collection_specific_labels():
    hadith = tools._compact(
        "hadith",
        {"payload": {"ids": "bukhari:1.0", "text": "نص", "book": "bukhari", "grade": "صحيح"}},
    )
    assert hadith["book"] == "bukhari" and hadith["grade"] == "صحيح"

    book = tools._compact(
        "books",
        {"payload": {"ids": "0:12:3", "text": "نص", "book_name": "الزهد", "surah": "x"}},
    )
    assert book["book_name"] == "الزهد"
    assert "surah" not in book  # not a books field


def test_compact_keeps_the_authors_label_the_payload_really_has():
    # The books/sunnah payload field is `authors` (#25); a label list that still
    # said `all_authors` would drop the author from every compact hit.
    for collection in ("books", "sunnah"):
        row = tools._compact(
            collection,
            {"payload": {"ids": "1:2:3", "text": "نص", "authors": "حرب الكرماني", "all_authors": "x"}},
        )
        assert row["authors"] == "حرب الكرماني"
        assert "all_authors" not in row


def test_get_chunk_delegates_to_by_id(monkeypatch):
    monkeypatch.setattr(
        tools, "retrieval", SimpleNamespace(by_id=lambda c, i: {"collection": c, "id": i})
    )
    assert tools.get_chunk("quran", "2:255") == {"collection": "quran", "id": "2:255"}


# Books `ids` repeat inside a book (seeded from a chunk number that restarts), so
# a books citation names the Qdrant point too.
TITLE = SimpleNamespace(id=15555, payload={"ids": "17:20878:0", "text": "مدونة الحنابلة"})
PASSAGE = SimpleNamespace(id=15560, payload={"ids": "17:20878:0", "text": "يتوضا بالنبيذ"})


class _Books:
    def retrieve(self, collection_name, ids, with_vectors=False):
        return [p for p in (TITLE, PASSAGE) if p.id in ids]

    def scroll(self, collection_name, scroll_filter=None, limit=10, with_vectors=False):
        return [TITLE, PASSAGE][:limit], None


def _books() -> Retrieval:
    r = Retrieval(url="http://127.0.0.1:1")
    r.__dict__["client"] = _Books()
    return r


def test_a_books_hit_is_cited_by_its_point():
    assert tools._compact("books", {"id": 15560, "payload": PASSAGE.payload})["ids"] == "17:20878:0@15560"
    assert tools._compact("sunnah", {"id": 9, "payload": {"ids": "3:4:5"}})["ids"] == "3:4:5"


def test_a_point_id_returns_that_chunk_not_the_first_with_the_same_ids():
    out = _books().by_id("books", "17:20878:0@15560")
    assert out["text"] == "يتوضا بالنبيذ" and out["ids"] == "17:20878:0@15560"


def test_a_point_id_whose_ids_do_not_match_is_not_found():
    """After a re-seed the same point id can hold another chunk."""
    assert _books().by_id("books", "1:2:3@15560")["error"] == "not_found"


def test_an_id_shared_by_several_chunks_is_ambiguous_not_the_first():
    assert _books().by_id("books", "17:20878:0")["error"] == "ambiguous"


def test_get_book_returns_a_citable_point_id():
    assert _books().by_book("books", 20878, 0)["ids"] == "17:20878:0@15555"
