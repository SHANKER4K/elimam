"""The words of a stored record that a reader should see, or that were cited."""

from __future__ import annotations

import re

from pyarabic.araby import ALEFAT_PATTERN, DIACRITICS
from rapidfuzz import fuzz

# Below this the anchor is not in the chunk; emit the whole chunk instead of a
# wrong span. Calibrated on 2:255: exact 100, one-word typo 95, absent < 60.
MATCH_CUTOFF = 80

_DROP = set(DIACRITICS) | {"\u200f"}

# Shamela markers inside stored text: `<<51>>` is the page of the record (the
# prompt reads it from tool results), `⦗٢٤٤⦘` a printed-page break, which
# usually falls mid-sentence. Neither belongs in a card.
_PAGE_MARKER_RE = re.compile(r"\s*<<\d+>>")
_PRINT_PAGE_RE = re.compile(r"\s*⦗[^⦘]*⦘\s*")


def _normalize(text: str) -> tuple[str, list[int]]:
    """Preprocessed text plus a map from normalized to original offsets.

    pyarabic deletes characters, so indices are not comparable across the two
    strings; the map is what lets us slice the original chunk and keep its
    diacritics.
    """
    chars: list[str] = []
    index: list[int] = []

    for position, char in enumerate(text):
        if char in _DROP:
            continue
        chars.append(ALEFAT_PATTERN.sub("ا", char))
        index.append(position)

    return "".join(chars), index


def clean_chunk(text: str) -> str:
    """Stored text as a reader should see it: no page markers, `\\n` lines.

    No blank lines either: the text goes inside a tag in the markdown answer,
    and a blank line there ends the HTML block, splitting the card in two.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _PRINT_PAGE_RE.sub(" ", text)
    text = _PAGE_MARKER_RE.sub("", text)
    return re.sub(r"\n\s*\n", "\n", text).strip()


def is_page_record(collection: str, payload: dict) -> bool:
    """A `sunnah` point that holds a whole book page, not one narration.

    Books of عِلَل and the like are seeded page by page, with no athar number
    (`athar_number == -1`): showing the whole record would show the whole page,
    once per tag (#85).
    """
    return collection == "sunnah" and payload.get("athar_number") == -1


def match_span(chunk: str, anchor: str, whole_line: bool = False) -> tuple[str, str]:
    """Locate `anchor` inside `chunk`; returns (canonical text, match kind).

    `whole_line` widens the span to the lines it touches.
    """
    anchor = anchor.strip()
    if not anchor:
        return chunk, "fallback"

    chunk_norm, index = _normalize(chunk)
    anchor_norm, _ = _normalize(anchor)

    alignment = fuzz.partial_ratio_alignment(
        anchor_norm, chunk_norm, score_cutoff=MATCH_CUTOFF
    )
    if alignment is None:
        return chunk, "fallback"

    start = index[alignment.dest_start]
    end = index[alignment.dest_end - 1] + 1
    if whole_line:
        start = chunk.rfind("\n", 0, start) + 1
        end = chunk.find("\n", end) if "\n" in chunk[end:] else len(chunk)

    return chunk[start:end].strip(), ("exact" if alignment.score == 100.0 else "fuzzy")
