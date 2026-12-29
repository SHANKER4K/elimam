"""Retrieval package checks that need no Qdrant, model service or network."""

import asyncio
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api import search as search_api
from retrieval import Retrieval, get_chunk, search
from retrieval.retrieve import alias_for
from retrieval.schemas import (
    QuranFilters,
    QuranId,
    SearchRequest,
    ShamelaFilters,
)
from retrieval import tools


def test_constructing_and_filtering_creates_no_clients():
    r = Retrieval(url="http://127.0.0.1:1")

    assert "client" not in r.__dict__
    assert "sparse_model" not in r.__dict__
    assert "embedding_client" not in r.__dict__
    assert "store" not in r.__dict__

    assert r.preprocess("بِسْمِ اللَّهِ") == "بسم الله"
    # Exact match to research/.../common.py::normalize_arabic: diacritics and
    # dagger alif go, but alef forms (including alef wasla) are NOT folded.
    assert r.preprocess("الرَّحْمَٰنِ") == "الرحمن"
    assert r.preprocess("ٱلْحَمْدُ") == "ٱلحمد"
    assert r.preprocess("قَالَ  يَا   آمِنُوا\u200f") == "قال يا آمنوا\u200f"


def test_build_filter_maps_every_value_shape():
    assert Retrieval.build_filter(None) is None
    assert Retrieval.build_filter(QuranFilters()) is None

    any_filter = Retrieval.build_filter(QuranFilters(surah_number=[1, 2]))
    assert any_filter.must[0].key == "surah_number"
    assert any_filter.must[0].match.any == [1, 2]

    value_filter = Retrieval.build_filter(ShamelaFilters(author="ابن تيمية"))
    assert value_filter.must[0].key == "author"
    assert value_filter.must[0].match.value == "ابن تيمية"

    bool_filter = Retrieval.build_filter(ShamelaFilters(has_footnotes=True))
    assert bool_filter.must[0].key == "has_footnotes"
    assert bool_filter.must[0].match.value is True

    range_filter = Retrieval.build_filter(QuranFilters(surah_number={"gte": 5}))
    assert range_filter.must[0].range.gte == 5

    eq_filter = Retrieval.build_filter(QuranFilters(surah_number={"eq": 7}))
    assert eq_filter.must[0].match.value == 7


def test_search_request_rejects_cross_collection_filters():
    ok = SearchRequest(
        collection="quran", query_text="الرحمن", filters={"surah_number": [1, 2]}
    )
    assert ok.filters.surah_number == [1, 2]

    assert SearchRequest(
        collection="hadith", query_text="العلم", filters={"author": "ابن عبد البر"}
    ).filters.author == "ابن عبد البر"
    assert SearchRequest(collection="books", query_text="العلم", filters={}).filters is None

    try:
        SearchRequest(collection="hadith", query_text="x", filters={"surah_number": 1})
    except ValidationError:
        pass
    else:
        raise AssertionError("Quran filter on a Shamela collection must not validate")

    try:
        SearchRequest(collection="quran", query_text="x", filters={"author": "x"})
    except ValidationError:
        pass
    else:
        raise AssertionError("Shamela filter on quran must not validate")


def test_alias_for_and_retrieve_dispatches_on_mode():
    assert alias_for("hadith") == "approved_hadith_v1"

    r = Retrieval(url="http://127.0.0.1:1")
    calls = []

    async def fake_points(collection, query_text, limit, query_filter):
        calls.append(collection)
        return []

    for mode in ("dense", "sparse", "hybrid"):
        r.__dict__[f"_{mode}_points"] = fake_points
        assert asyncio.run(
            r.retrieve(collection="hadith", query_text="العلم", mode=mode)
        ) == []

    assert calls == ["hadith", "hadith", "hadith"]


def test_retrieve_enriches_points_from_sqlite_store():
    r = Retrieval(url="http://127.0.0.1:1")
    r.__dict__["store"] = SimpleNamespace(
        get_chunk=lambda collection, chunk_id: {
            "chunk_id": chunk_id,
            "ids": chunk_id,
            "text": "النص الكامل",
            "book_name": "صحيح البخاري",
            "author": "البخاري",
        }
    )
    points = [
        {
            "id": "uuid-1",
            "score": 0.9,
            "payload": {"chunk_id": "x:fc450:1", "book_id": 1, "collection": "hadith"},
        }
    ]
    out = r._enrich("hadith", points)
    assert out[0]["payload"]["text"] == "النص الكامل"
    assert out[0]["payload"]["ids"] == "x:fc450:1"
    assert out[0]["payload"]["book_name"] == "صحيح البخاري"


def test_sqlite_enrichment_keeps_quran_payload_text():
    r = Retrieval(url="http://127.0.0.1:1")
    points = [{"id": 1, "payload": {"ids": "2:255", "text": "اللَّهُ"}}]
    out = r._enrich("quran", points)
    assert out[0]["payload"]["text"] == "اللَّهُ"
    assert out[0]["payload"]["collection"] == "quran"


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


def test_search_tool_clamps_top_k_and_compacts(monkeypatch):
    seen = {}

    async def fake_retrieve(**kwargs):
        seen.update(kwargs)
        return [
            {
                "id": 1,
                "score": 0.75,
                "payload": {
                    "chunk_id": "2:fc450:0",
                    "ids": "2:fc450:0",
                    "text": "نص طويل " * 100,
                    "book_name": "كتاب",
                    "author": "مؤلف",
                    "category_name": "العقيدة",
                },
            }
        ]

    monkeypatch.setattr(tools, "retrieval", SimpleNamespace(retrieve=fake_retrieve))
    rows = asyncio.run(tools.search("books", "العقيدة", top_k=5000))

    assert seen["top_k"] == tools.MAX_TOP_K
    row = rows[0]
    assert row["ids"] == "2:fc450:0"
    assert row["book_name"] == "كتاب" and row["author"] == "مؤلف"
    assert len(row["preview"]) == tools.PREVIEW_CHARS + 1
    assert "text" not in row and "chunk_id" not in row


def test_compact_keeps_only_the_collections_labels():
    quran = tools._compact(
        "quran",
        {"payload": {"ids": "2:255", "text": "نص", "surah": "البقرة", "author": "x"}},
    )
    assert quran["surah"] == "البقرة" and "author" not in quran

    book = tools._compact(
        "books",
        {
            "payload": {
                "ids": "x",
                "text": "نص",
                "book_name": "الزهد",
                "category_name": "الرقائق",
                "surah": "x",
            }
        },
    )
    assert book["book_name"] == "الزهد" and "surah" not in book


def test_get_chunk_and_get_quran_delegate(monkeypatch):
    calls = []
    fake = SimpleNamespace(by_id=lambda c, i: calls.append((c, i)) or {"collection": c, "ids": i})
    monkeypatch.setattr("retrieval.tools.retrieval", fake)
    assert get_chunk("hadith", "1:fc450:0") == {"collection": "hadith", "ids": "1:fc450:0"}
    assert tools.get_quran(QuranId(ids="2:255")) == {"collection": "quran", "ids": "2:255"}
    assert calls == [("hadith", "1:fc450:0"), ("quran", "2:255")]


def test_search_tool_turns_bad_filters_into_error_result(monkeypatch):
    async def unreachable(**kwargs):
        raise AssertionError("retrieval must not be called with invalid filters")

    monkeypatch.setattr(tools, "retrieval", SimpleNamespace(retrieve=unreachable))
    rows = asyncio.run(tools.search("hadith", "العلم", filters={"surah_number": 1}))
    assert rows and "error" in rows[0]
