"""Retrieval over the curated Shamela4 corpus in local Qdrant.

One class owns the retrieval mechanism: Qdrant client, Mizan query embedding
(`/embed` HTTP service), Arabic BM25 sparse vectors, filter building, hybrid RRF
search, and the SQLite join that returns the stored text and book metadata.
Heavy clients are created lazily on first use, so importing this module needs no
Qdrant, no model and no network.

Collections (queried through their public aliases `approved_<name>_v1`):
    quran, hadith, athar, tafsir, hadith_studies, books
"""

from __future__ import annotations

import logging
import os
from functools import cached_property
from typing import Any, Literal, get_args

import httpx
from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from .normalize import normalize_arabic
from .schemas import CollectionName, IntRangeFilter
from .store import ChunkStore

load_dotenv()

COLLECTIONS: tuple[str, ...] = get_args(CollectionName)
SHAMELA_COLLECTIONS: tuple[str, ...] = (
    "hadith",
    "athar",
    "tafsir",
    "hadith_studies",
    "books",
)
RetrievalMode = Literal["hybrid", "dense", "sparse"]
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"
EMBEDDING_DIM = 768
HYBRID_POOL_MIN = 80

logger = logging.getLogger(__name__)


def alias_for(collection: str) -> str:
    return f"approved_{collection}_v1"


class Retrieval:
    def __init__(
        self,
        *,
        url: str | None = None,
        api_key: str | None = None,
        embedding_url: str | None = None,
        data_dir: str | None = None,
    ) -> None:
        self.url = url or os.environ.get("QDRANT_URL", "http://localhost:6333")
        self.api_key = api_key if api_key is not None else os.environ.get("QDRANT_API_KEY")
        self.embedding_url = embedding_url or os.environ.get(
            "EMBEDDING_URL", "http://embedding:80"
        )
        self.data_dir = data_dir

    # -----------------------------
    # Lazily created dependencies
    # -----------------------------

    @cached_property
    def client(self) -> QdrantClient:
        return QdrantClient(
            url=self.url,
            api_key=self.api_key or None,
            timeout=60,
        )

    @cached_property
    def sparse_model(self) -> SparseTextEmbedding:
        return SparseTextEmbedding(
            model_name="Qdrant/bm25",
            language="arabic",
        )

    @cached_property
    def embedding_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.embedding_url, timeout=60.0)

    @cached_property
    def store(self) -> ChunkStore:
        return ChunkStore(self.data_dir)

    # -----------------------------
    # Text and vectors
    # -----------------------------

    @staticmethod
    def preprocess(text: str) -> str:
        """Normalize exactly as the indexed `fc450` text was normalized."""
        return normalize_arabic(text)

    async def dense_vector(self, text: str) -> list[float]:
        response = await self.embedding_client.post(
            "/embed",
            json={"inputs": [self.preprocess(text)]},
        )
        response.raise_for_status()
        vectors = response.json()
        if not isinstance(vectors, list) or len(vectors) != 1:
            raise ValueError("embedding service returned an unexpected response")
        vector = vectors[0]
        if len(vector) != EMBEDDING_DIM:
            raise ValueError(
                f"embedding service returned dim={len(vector)}, expected {EMBEDDING_DIM}"
            )
        return vector

    def sparse_vector(self, text: str) -> models.SparseVector:
        vector = next(iter(self.sparse_model.query_embed([self.preprocess(text)])))
        return models.SparseVector(
            indices=vector.indices.tolist(),
            values=vector.values.tolist(),
        )

    # -----------------------------
    # Filters
    # -----------------------------

    @staticmethod
    def build_filter(filters: BaseModel | None) -> models.Filter | None:
        if filters is None or not filters.model_fields_set:
            return None

        conditions: list[models.Condition] = []
        for key in filters.model_fields_set:
            value = getattr(filters, key)
            if value is None:
                continue

            if isinstance(value, list):
                conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchAny(any=value),
                    )
                )
                continue

            if isinstance(value, IntRangeFilter):
                if value.eq is not None:
                    conditions.append(
                        models.FieldCondition(
                            key=key,
                            match=models.MatchValue(value=value.eq),
                        )
                    )
                ranges = {
                    operator: getattr(value, operator)
                    for operator in ("lt", "gt", "lte", "gte")
                    if getattr(value, operator) is not None
                }
                if ranges:
                    conditions.append(
                        models.FieldCondition(key=key, range=models.Range(**ranges))
                    )
                continue

            conditions.append(
                models.FieldCondition(key=key, match=models.MatchValue(value=value))
            )

        return models.Filter(must=conditions) if conditions else None

    # -----------------------------
    # Candidate generation
    # -----------------------------

    def _query_points(
        self,
        *,
        collection: str,
        query: Any,
        using: str,
        limit: int,
        query_filter: models.Filter | None,
    ) -> list[dict[str, Any]]:
        result = self.client.query_points(
            collection_name=alias_for(collection),
            query=query,
            using=using,
            limit=limit,
            with_payload=True,
            with_vectors=False,
            query_filter=query_filter,
        )
        return [point.model_dump() for point in result.points]

    async def _dense_points(
        self,
        collection: str,
        query_text: str,
        limit: int,
        query_filter: models.Filter | None,
    ) -> list[dict[str, Any]]:
        return self._query_points(
            collection=collection,
            query=await self.dense_vector(query_text),
            using=DENSE_VECTOR_NAME,
            limit=limit,
            query_filter=query_filter,
        )

    async def _sparse_points(
        self,
        collection: str,
        query_text: str,
        limit: int,
        query_filter: models.Filter | None,
    ) -> list[dict[str, Any]]:
        return self._query_points(
            collection=collection,
            query=self.sparse_vector(query_text),
            using=SPARSE_VECTOR_NAME,
            limit=limit,
            query_filter=query_filter,
        )

    async def _hybrid_points(
        self,
        collection: str,
        query_text: str,
        limit: int,
        query_filter: models.Filter | None,
    ) -> list[dict[str, Any]]:
        pool = max(HYBRID_POOL_MIN, limit * 4)
        result = self.client.query_points(
            collection_name=alias_for(collection),
            prefetch=[
                models.Prefetch(
                    query=await self.dense_vector(query_text),
                    using=DENSE_VECTOR_NAME,
                    limit=pool,
                ),
                models.Prefetch(
                    query=self.sparse_vector(query_text),
                    using=SPARSE_VECTOR_NAME,
                    limit=pool,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
            with_vectors=False,
            query_filter=query_filter,
        )
        return [point.model_dump() for point in result.points]

    # -----------------------------
    # Enrichment from SQLite
    # -----------------------------

    def _enrich(self, collection: str, points: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not points:
            return points
        if collection == "quran":
            for point in points:
                payload = dict(point.get("payload") or {})
                payload["collection"] = "quran"
                point["payload"] = payload
            return points

        enriched: list[dict[str, Any]] = []
        for point in points:
            payload = dict(point.get("payload") or {})
            chunk_id = payload.get("chunk_id") or payload.get("ids")
            if isinstance(chunk_id, str):
                chunk = self.store.get_chunk(collection, chunk_id)
                if chunk is not None:
                    # Qdrant payload is filter metadata; SQLite is the source of
                    # truth for text + book labels. Overlay to keep one shape.
                    payload = {**payload, **chunk}
                else:
                    logger.warning(
                        "chunk_missing_from_sqlite",
                        extra={"collection": collection, "chunk_id": chunk_id},
                    )
            payload["ids"] = payload.get("chunk_id") or payload.get("ids")
            point["payload"] = payload
            enriched.append(point)
        return enriched

    # -----------------------------
    # Public retrieval
    # -----------------------------

    async def retrieve(
        self,
        *,
        collection: CollectionName,
        query_text: str,
        top_k: int = 10,
        rerank_pool: int = 50,
        filters: BaseModel | None = None,
        mode: RetrievalMode = "hybrid",
        rerank: bool = True,
    ) -> list[dict[str, Any]]:
        """Search one curated collection and return full enriched points.

        `mode` selects dense (Mizan cosine), sparse (Arabic BM25) or hybrid
        (dense + sparse RRF, the default). Reranking was removed from this
        pipeline; `rerank` and `rerank_pool` remain accepted for API
        compatibility and are ignored.
        """
        if collection not in COLLECTIONS:
            raise ValueError(f"unknown collection: {collection}")
        query_text = self.preprocess(query_text)
        query_filter = self.build_filter(filters)
        fetchers = {
            "dense": self._dense_points,
            "sparse": self._sparse_points,
            "hybrid": self._hybrid_points,
        }
        points = await fetchers[mode](collection, query_text, top_k, query_filter)
        return self._enrich(collection, points)

    def by_id(self, collection: str, key: str) -> dict[str, Any]:
        """Fetch one record by its citation id: chunk_id for Shamela, ids for quran."""
        if collection == "quran":
            points, _ = self.client.scroll(
                collection_name=alias_for("quran"),
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="ids",
                            match=models.MatchValue(value=key),
                        )
                    ]
                ),
                limit=2,
                with_payload=True,
                with_vectors=False,
            )
            if not points:
                return self.not_found(collection, key)
            payload = dict(points[0].payload or {})
            payload["collection"] = "quran"
            payload.setdefault("ids", key)
            return payload

        chunk = self.store.get_chunk(collection, key)
        if chunk is None:
            return self.not_found(collection, key)
        return chunk

    def by_any_id(self, key: str) -> dict[str, Any]:
        """Fetch a Shamela chunk by id without knowing its collection."""
        chunk = self.store.get_chunk_any(key)
        if chunk is None:
            return self.not_found("", key)
        return chunk

    def with_words(self, text: str, limit: int = 30) -> list[tuple[str, dict[str, Any]]]:
        """Other hadith/athar records sharing words with `text` (BM25 only)."""
        vector = self.sparse_vector(self.preprocess(text))
        found: list[tuple[str, dict[str, Any]]] = []
        for collection in ("hadith", "athar"):
            points = self._query_points(
                collection=collection,
                query=vector,
                using=SPARSE_VECTOR_NAME,
                limit=limit,
                query_filter=None,
            )
            for point in self._enrich(collection, points):
                found.append((collection, point["payload"]))
        return found

    def by_book(self, collection: str, book_id: int, chunk_index: int) -> dict[str, Any]:
        """Fetch one Shamela chunk by book id + chunk index (SQLite lookup)."""
        if collection not in SHAMELA_COLLECTIONS:
            return self.not_found(collection, f"{book_id}:{chunk_index}")
        chunk = self.store.get_by_book(collection, book_id, chunk_index)
        if chunk is None:
            return self.not_found(collection, f"{book_id}:{chunk_index}")
        return chunk

    def find_books(
        self, name: str, collection: str | None = None, limit: int = 5
    ) -> list[dict[str, Any]]:
        return self.store.find_books(name, collection=collection, limit=limit)

    def find_categories(self, name: str, limit: int = 8) -> list[dict[str, Any]]:
        return self.store.find_categories(name, limit=limit)

    @staticmethod
    def not_found(collection: str, key: str) -> dict[str, Any]:
        return {"error": "not_found", "collection": collection, "id": key}

    def setup_indexes(self, collections: dict[str, str] | None = None) -> None:
        """No-op kept for compatibility; indexes are created during ingestion."""
        return None


# One process-wide instance. Dependencies stay lazy, so importing the package
# remains free of network/model/database work.
retrieval = Retrieval()
