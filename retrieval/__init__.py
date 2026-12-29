"""Retrieval layer for the curated Shamela4 corpus.

    from retrieval import retrieval, get_chunk, search

    await search("hadith", "إنما الأعمال بالنيات", top_k=5)
    chunk = get_chunk("hadith", "5821:fc450:00047")

Collections live in local Qdrant behind aliases `approved_<name>_v1`; dense
vectors are Mizan-Embeddings-0.1B (768-d), sparse vectors are Arabic
`Qdrant/bm25`, and original text is joined from SQLite.
"""

from .isnad import get_isnad
from .citations import (
    CitationRenderer,
    CitationStream,
    plain_text,
    render_citations,
    render_plain,
)
from .retrieve import (
    COLLECTIONS,
    SHAMELA_COLLECTIONS,
    Retrieval,
    RetrievalMode,
    alias_for,
    retrieval,
)
from .schemas import (
    CollectionName,
    IntFilter,
    IntRangeFilter,
    QuranFilters,
    QuranId,
    SearchRequest,
    ShamelaFilters,
    StrFilter,
)
from .tools import (
    find_book,
    find_category,
    get_chunk,
    get_quran,
    search,
)
