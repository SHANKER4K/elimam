"""Request and filter models for the curated Shamela4 corpus."""

from __future__ import annotations

from typing import Annotated, Literal, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    conlist,
    model_validator,
)

CollectionName = Literal[
    "quran",
    "hadith",
    "athar",
    "tafsir",
    "hadith_studies",
    "books",
]


class QuranId(BaseModel):
    ids: str = Field(description="Surah:ayah id, e.g. 2:255")


class IntRangeFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    eq: StrictInt | None = None
    lt: StrictInt | None = None
    gt: StrictInt | None = None
    lte: StrictInt | None = None
    gte: StrictInt | None = None

    @model_validator(mode="after")
    def require_operator(self):
        if not self.model_fields_set:
            raise ValueError("at least one comparison operator is required")
        return self


IntFilter: TypeAlias = StrictInt | conlist(StrictInt, min_length=1) | IntRangeFilter
StrFilter: TypeAlias = StrictStr | conlist(StrictStr, min_length=1)


class QuranFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    surah_number: IntFilter | None = None
    surah: StrFilter | None = None
    ayah_number: IntFilter | None = None


class ShamelaFilters(BaseModel):
    """Filters shared by all Shamela collections (payload fields are indexed)."""

    model_config = ConfigDict(extra="forbid")

    book_id: IntFilter | None = None
    author: StrFilter | None = None
    category: StrFilter | None = None
    book_type_label: StrFilter | None = None
    has_footnotes: StrictBool | None = None


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    collection: CollectionName
    query_text: StrictStr = Field(min_length=1)
    top_k: StrictInt = Field(default=10, ge=1)
    filters: QuranFilters | ShamelaFilters | None = None
    # Kept in the schema so existing clients can send it; reranking was removed
    # (RRF hybrid retrieval is the final ordering in the curated corpus).
    rerank_pool: StrictInt = Field(default=50, ge=1)

    @model_validator(mode="after")
    def validate_filter_kind(self):
        if self.filters is not None and not self.filters.model_fields_set:
            self.filters = None
        if self.collection == "quran":
            if isinstance(self.filters, ShamelaFilters):
                raise ValueError("quran search accepts only surah/surah_number/ayah_number filters")
        elif isinstance(self.filters, QuranFilters):
            raise ValueError(
                "Shamela collections accept only book_id/author/category/book_type_label/has_footnotes filters"
            )
        return self
