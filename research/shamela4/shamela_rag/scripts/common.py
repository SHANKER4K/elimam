import json
import os
import re
import sqlite3
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
META = DATA / "meta"
PILOT = DATA / "pilot"
ARTIFACTS = ROOT / "artifacts"
DB_PATH = DATA / "shamela_pilot.sqlite"

PILOT_IDS = [706, 683, 1220, 6494, 3264, 305, 4791, 995, 2111, 1680, 37, 36, 1009, 4122, 5841, 3016, 3543, 3276, 1]

CATEGORY_EN = {
    1: "Aqeedah / Creed",
    2: "Sects & Refutations",
    3: "Tafsir / Quran Exegesis",
    4: "Quranic Sciences & Usul al-Tafsir",
    5: "Tajwid & Qira'at",
    6: "Hadith Collections (Kutub al-Sunnah)",
    7: "Hadith Commentaries",
    8: "Takhrij & Hadith Atraf",
    9: "Hadith Ilal & Questions",
    10: "Hadith Sciences (Mustalah)",
    11: "Usul al-Fiqh",
    12: "Fiqh Sciences & Legal Maxims",
    13: "Logic",
    14: "Hanafi Fiqh",
    15: "Maliki Fiqh",
    16: "Shafi'i Fiqh",
    17: "Hanbali Fiqh",
    18: "General / Comparative Fiqh",
    19: "Fiqh Issues & Monographs",
    20: "Sharia Policy & Judiciary",
    21: "Inheritance & Wills",
    22: "Fatwas",
    23: "Riqaq, Adab & Adhkar",
    24: "Prophetic Biography (Sirah)",
    25: "History",
    26: "Biographies & Tabaqat",
    27: "Genealogy",
    28: "Lands & Travel",
    29: "Language Books",
    30: "Ghareeb & Dictionaries",
    31: "Grammar & Morphology (Nahw/Sarf)",
    32: "Literature / Adab",
    33: "Prosody & Rhyme",
    34: "Poetry & Diwans",
    35: "Rhetoric (Balagha)",
    36: "Compilations / Jawami'",
    37: "Book Indexes & Catalogues",
    38: "Medicine",
    39: "General Books",
    40: "Other Sciences",
}


def category_family(cid: int) -> str:
    if cid in range(1, 6):
        return "aqeedah_quran"
    if cid in range(6, 11):
        return "hadith_sciences"
    if cid in (11, 12):
        return "fiqh_usul_fatwa"
    if cid in range(14, 23):
        return "fiqh_usul_fatwa"
    if cid in range(23, 29):
        return "spirituality_history_bio"
    if cid in (13, 29, 30, 31, 32, 33, 34, 35, 38, 40):
        return "language_literature_other"
    return "compilations_reference_general"


def load_books_index() -> list[dict]:
    with open(META / "books_index.json", encoding="utf-8") as f:
        return json.load(f)


def connect(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# Arabic diacritics, Quranic annotation marks, dagger alif, tatweel.
DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
TAG_RE = re.compile(r"<[^>]+>")
IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE | re.DOTALL)
FOOTNOTE_MARK_RE = re.compile(r"\(¬[^)]{0,12}\)")
PAGE_BRACKET_RE = re.compile(r"[⦗⦘]")
WHITESPACE_RE = re.compile(r"[ \t\u00A0]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_markup(raw: str | None) -> str:
    """Strip Shamela markup while preserving meaningful text.

    - removes <img> (including base64 payloads)
    - drops tags but keeps their text content
    - keeps footnote text, removes footnote markers/page brackets
    - converts CRLF/CR to LF and trims
    """
    if not raw:
        return ""
    s = raw.replace("\r\n", "\n").replace("\r", "\n")
    s = IMG_RE.sub(" ", s)
    s = TAG_RE.sub("", s)
    s = s.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"')
    s = FOOTNOTE_MARK_RE.sub(" ", s)
    s = PAGE_BRACKET_RE.sub(" ", s)
    s = s.replace("\u200f", " ").replace("\u200e", " ")
    s = WHITESPACE_RE.sub(" ", s)
    s = MULTI_NEWLINE_RE.sub("\n\n", s)
    return s.strip()


def normalize_arabic(text: str) -> str:
    """Normalization for embedding/BM25. Mandatory: strip diacritics/tatweel."""
    s = DIACRITICS_RE.sub("", text)
    s = WHITESPACE_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def strip_tashkeel(text: str) -> str:
    return DIACRITICS_RE.sub("", text)
