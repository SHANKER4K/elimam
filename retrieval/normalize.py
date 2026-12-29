"""The exact text normalization used to build the fc450 index.

The corpus embeddings and BM25 vectors were produced with this function
(`research/shamela4/shamela_rag/scripts/common.py::normalize_arabic`): strip
Arabic diacritics/Quranic marks/dagger alif/tatweel, collapse whitespace, and
do NOT fold alef forms. The query side must call the same function; changing it
would silently move queries off the indexed vectors.
"""

from __future__ import annotations

import re

DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
SPACE_RE = re.compile(r"[ \t\u00A0]+")


def normalize_arabic(text: str) -> str:
    s = DIACRITICS_RE.sub("", text)
    s = SPACE_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def fold_for_match(text: str) -> str:
    """Fuzzy title matching only: also fold teh marbuta to heh."""
    return normalize_arabic(text).replace("ة", "ه")
