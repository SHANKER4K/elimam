"""Source citation tags for the curated Shamela4 corpus.

Examples:
    <quran id="2:255">لا تأخذه سنة</quran>
    <hadith id="144:fc450:00031">إنما الأعمال بالنيات</hadith>
    <athar id="...">...</athar>
    <tafsir id="...">...</tafsir>
    <book id="...">...</book>
    <study id="...">...</study>

Ids are chunk ids as returned by the search tools (for quran: surah:ayah).
The model wraps the whole quoted passage in one tag, copied from the retrieved
record without diacritics; the renderer replaces that inner text with the
source text (the whole record for hadith/athar/tafsir/studies, the matched span
for Quran and books), so a diacritic-free or slightly misspelled quote lands on
the right words with the source's own diacritics. The prompt forbids wrapping
only a fragment of the quote, because untagged words outside the tag would be
unverified prose. Unknown ids are dropped (keeping the words as prose), so a
fabricated citation cannot create a card.

The same pass exists twice on purpose:
- `CitationStream` rewrites text as it streams, holding back a partial tag;
- `render` rewrites a finished text (used when persisting a message, so cards
  survive a reload without persisting tool results).
"""

from __future__ import annotations

import html
import logging
import re
from typing import Any, Callable

from . import isnad
from .passage import clean_chunk, match_span
from .retrieve import retrieval

logger = logging.getLogger(__name__)

# Tag name -> retrieval collection.
TAG_COLLECTIONS = {
    "quran": "quran",
    "tafsir": "tafsir",
    "hadith": "hadith",
    "athar": "athar",
    "sunnah": "athar",
    "book": "books",
    "books": "books",
    "study": "hadith_studies",
    "hadith_studies": "hadith_studies",
    "isnad": "isnad",
}

# Collections whose whole record is shown as one card rather than only the
# anchor span. Books keep the cited span (a chunk may be a long section).
WHOLE_RECORD_COLLECTIONS = {"hadith", "athar", "tafsir", "hadith_studies"}

# Payload fields copied onto the rendered tag so a UI can label the card.
LABEL_FIELDS = (
    "surah",
    "surah_number",
    "ayah_number",
    "book_name",
    "author",
    "category_name",
    "unit_type",
    "page_start",
    "page_end",
)

_TAG_RE = re.compile(
    r"<(?P<name>quran|tafsir|hadith|athar|sunnah|book|books|study|hadith_studies|isnad)\b"
    r"(?P<attrs>[^>]*?)(?:/>|>(?P<inner>.*?)</(?P=name)>)",
    re.S,
)
_ATTR_RE = re.compile(r'(\w+)="([^"]*)"')

Lookup = Callable[[str, str], Any]


class CitationRenderer:
    def __init__(self, lookup: Lookup | None = None) -> None:
        self.lookup = lookup or retrieval.by_id

    def resolve(
        self, name: str, attrs: dict[str, str], anchor: str
    ) -> tuple[str, dict] | None:
        """Turn one tag into (rendered tag, card); None when the id is unknown."""
        collection = TAG_COLLECTIONS[name]
        ids = attrs.get("id")
        if not ids:
            return None

        if name == "isnad":
            return self._isnad_card(ids, html.unescape(attrs.get("of") or "") or anchor)

        try:
            payload = self.lookup(collection, ids)
        except Exception:
            # A search outage must not cost the answer: the words stay, uncarded.
            logger.warning("citation_lookup_failed", exc_info=True, extra={"ids": ids})
            return None
        # A miss is a non-empty dict too (`Retrieval.not_found`).
        if not isinstance(payload, dict) or not payload or "error" in payload:
            return None

        chunk = clean_chunk(payload.get("text") or "")
        span, match = match_span(chunk, html.unescape(anchor or ""))
        text = chunk if collection in WHOLE_RECORD_COLLECTIONS else span

        labels = {k: payload[k] for k in LABEL_FIELDS if payload.get(k) is not None}
        rendered = _render_tag(name, {"id": ids, "match": match, **labels}, text)

        card = {
            "collection": collection,
            "ids": ids,
            "match": match,
            "text": text,
            "tag": rendered,
            **labels,
        }
        return rendered, card

    def _isnad_card(self, ids: str, words: str) -> tuple[str, dict] | None:
        """The drawing of a narration's chains, resolved by isnad.draw()."""
        try:
            drawing = isnad.draw(ids, words, self.lookup)
        except Exception:
            logger.warning("isnad_lookup_failed", exc_info=True, extra={"ids": ids})
            return None
        if drawing is None:
            return None
        text, labels = drawing
        rendered = _render_tag("isnad", {"id": ids, **labels}, text)
        card = {"collection": "isnad", "ids": ids, "text": text, "tag": rendered, **labels}
        # A block of its own, wherever in a line the model put the tag.
        return f"\n\n{rendered}\n\n", card

    def render(self, text: str) -> tuple[str, list[dict]]:
        """Rewrite every complete tag in a finished text."""
        cards: list[dict] = []
        seen: set[tuple[str, str, str]] = set()

        def replace(match: re.Match) -> str:
            attrs = dict(_ATTR_RE.findall(match.group("attrs")))
            resolved = self.resolve(
                match.group("name"), attrs, match.group("inner") or ""
            )
            if resolved is None:
                return match.group("inner") or ""
            rendered, card = resolved
            if _seen_before(card, seen):
                return ""
            cards.append(card)
            return rendered

        return _TAG_RE.sub(replace, text), cards

    def plain(self, text: str) -> str:
        """Strip the tags, keeping readable text and a bracketed reference."""
        return plain_text(text)


def _seen_before(card: dict, seen: set[tuple[str, str, str]]) -> bool:
    """True when this message already shows a card with the same text."""
    key = (card["collection"], card["ids"], card["text"])
    if key in seen:
        return True
    seen.add(key)
    return False


def _attrs_to_string(attrs: dict) -> str:
    return " ".join(
        f'{key}="{html.escape(str(value), quote=True)}"'
        for key, value in attrs.items()
    )


def _render_tag(name: str, attrs: dict, text: str) -> str:
    return (
        f"<{name} {_attrs_to_string(attrs)}>"
        f"{html.escape(text, quote=False)}</{name}>"
    )


def _reference(name: str, attrs: dict[str, str]) -> str:
    collection = TAG_COLLECTIONS[name]
    ids = attrs.get("id", "")

    if collection == "quran" and "surah" in attrs:
        ayah = attrs.get("ayah_number", "")
        return f"{attrs['surah']}: {ayah}".strip(": ")
    if attrs.get("book_name"):
        return f"{attrs['book_name']} ({ids})"
    return f"{collection}: {ids}"


def plain_text(text: str) -> str:
    def replace(match: re.Match) -> str:
        attrs = dict(_ATTR_RE.findall(match.group("attrs")))
        inner = html.unescape(match.group("inner") or "")
        return f"«{inner}» [{_reference(match.group('name'), attrs)}]"

    return _TAG_RE.sub(replace, text)


class CitationStream:
    """Rewrites a text stream tag by tag, holding back a partial tag."""

    def __init__(self, renderer: CitationRenderer | None = None) -> None:
        self.renderer = renderer or CitationRenderer()
        self.buffer = ""
        self.text = ""
        self.seen: set[tuple[str, str, str]] = set()

    def feed(self, delta: str) -> tuple[str, list[dict]]:
        self.buffer += delta
        out: list[str] = []
        cards: list[dict] = []

        while True:
            match = _TAG_RE.search(self.buffer)
            if match is None:
                cut = self.buffer.find("<")
                if cut == -1:
                    out.append(self.buffer)
                    self.buffer = ""
                else:
                    out.append(self.buffer[:cut])
                    self.buffer = self.buffer[cut:]
                break

            out.append(self.buffer[: match.start()])
            attrs = dict(_ATTR_RE.findall(match.group("attrs")))
            resolved = self.renderer.resolve(
                match.group("name"), attrs, match.group("inner") or ""
            )
            if resolved is None:
                out.append(match.group("inner") or "")
            else:
                rendered, card = resolved
                if not _seen_before(card, self.seen):
                    out.append(rendered)
                    cards.append(card)

            self.buffer = self.buffer[match.end() :]

        chunk = "".join(out)
        self.text += chunk
        return chunk, cards

    def flush(self) -> str:
        chunk, self.buffer = self.buffer, ""
        self.text += chunk
        return chunk


renderer = CitationRenderer()


def render_citations(text: str) -> str:
    return renderer.render(text)[0]


def render_plain(text: str) -> str:
    return renderer.plain(text)
