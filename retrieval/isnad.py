"""Who carried a narration to us: its chains, their men, and the drawing of them.

Two sources, one drawing:

- a hadith of the nine books linked to hadith-kg (CC-BY-4.0) has its chains
  stored in `isnad.sqlite` (scripts/build_isnad_db.py);
- anything else, an athar above all, is read from its own text (isnad_reader.py),
  its men are recognised by who heard whom (isnad_men.py), and the same words in
  our other books are its other ways.

The model never draws: it writes `<isnad id="bukhari:1.0"/>` or
`<isnad id="6:8216:12"/>` and citations.py puts `draw()` there, so no name in a
graph can be invented. A chain runs from the book's author upwards.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections.abc import Callable
from contextlib import closing
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

from .isnad_men import Men
from .isnad_reader import Reading, fold, links_in, name_key, read, unnamed, written
from .passage import clean_chunk, match_span
from .retrieve import retrieval

logger = logging.getLogger(__name__)

DB = Path(__file__).with_name("isnad.sqlite")

BOOK_TITLES = {
    "bukhari": "صحيح البخاري",
    "muslim": "صحيح مسلم",
    "abudawud": "سنن أبي داود",
    "tirmidhi": "جامع الترمذي",
    "nasai": "سنن النسائي",
    "ibnmajah": "سنن ابن ماجه",
    "malik": "موطأ مالك",
    "ahmad": "مسند أحمد",
    "darimi": "سنن الدارمي",
}

# "Narrators" of the dataset that are really a hole in the chain: an unnamed man,
# a break, a ta'liq, an irsal. Two of them are never the same man.
GAPS = frozenset({1131, 30000, 30001, 30002})

# ponytail: a fixed cut keeps the drawing readable and the tool result short. A
# full viewer is the way to see all of them (one hadith has 352 in these books).
MAX_CHAINS = 12

WEAK = 8  # narrators.level from here on: weak, unknown, abandoned, liar


class Chain(NamedTuple):
    record: int
    book: str
    narrators: tuple[int, ...]


class Isnads(NamedTuple):
    """Every known chain of one hadith in the nine books."""

    record: int  # the record of the hadith asked about
    covers: list[str]  # our ids in that record: it may hold several of ours
    chains: list[Chain]
    linked: dict[str, list[str]]  # book -> our ids that narrate it

    def shown(self) -> list[Chain]:
        """At most MAX_CHAINS: the hadith's own, then the books in turn."""
        order = list(BOOK_TITLES)
        turn: dict[str, int] = {}
        ranked = []
        for chain in self.chains:
            if chain.record == self.record:
                ranked.append(((0, 0, 0), chain))
                continue
            turn[chain.book] = turn.get(chain.book, 0) + 1
            ranked.append(((1, turn[chain.book], order.index(chain.book)), chain))
        ranked.sort(key=lambda pair: pair[0])
        return [chain for _, chain in ranked[:MAX_CHAINS]]


def _connect() -> sqlite3.Connection:
    # immutable: the file ships with the code and nothing writes to it.
    db = sqlite3.connect(
        f"{DB.as_uri()}?mode=ro&immutable=1", uri=True, check_same_thread=False
    )
    db.row_factory = sqlite3.Row
    return db


def _hadith_id(book: str, number: str) -> str:
    return f"{book}:{float(number)}"


def _load(db: sqlite3.Connection, ids: str) -> Isnads | None:
    """None when the hadith is not linked; no chains when it is but has none."""
    book, _, number = ids.partition(":")
    try:
        ids = _hadith_id(book, number)
    except ValueError:
        return None
    link = db.execute("SELECT record FROM links WHERE ids = ?", (ids,)).fetchone()
    if link is None:
        return None
    record = link["record"]
    covers = [
        row["ids"]
        for row in db.execute("SELECT ids FROM links WHERE record = ?", (record,))
    ]
    same_hadith = "SELECT id FROM records WHERE passage = (SELECT passage FROM records WHERE id = ?)"
    chains = [
        Chain(row["record"], row["book"], tuple(json.loads(row["narrators"])))
        for row in db.execute(
            "SELECT record, book, narrators FROM chains JOIN records ON id = record "
            f"WHERE record IN ({same_hadith}) ORDER BY record, n",
            (record,),
        )
    ]
    linked: dict[str, list[str]] = {}
    for row in db.execute(
        f"SELECT ids FROM links WHERE record IN ({same_hadith}) ORDER BY record",
        (record,),
    ):
        linked.setdefault(row["ids"].partition(":")[0], []).append(row["ids"])
    return Isnads(record, covers, chains, linked)


def _rows(db: sqlite3.Connection, men: set[int]) -> dict[int, sqlite3.Row]:
    marks = ",".join("?" * len(men))
    query = f"SELECT * FROM narrators WHERE id IN ({marks})"
    return {row["id"]: row for row in db.execute(query, list(men))}


def _narrators(db: sqlite3.Connection, chains: list[Chain]) -> dict[int, sqlite3.Row]:
    return _rows(db, {man for chain in chains for man in chain.narrators})


class Box(NamedTuple):
    key: str
    label: str
    kind: str = ""  # "weak", "gap" (a hole in the chain) or "unknown" (no grade known)


class Way(NamedTuple):
    """One chain as drawn: from the top of the tree down to the book."""

    boxes: list[Box]
    own: bool


PROPHET = Box("p", "النبي ﷺ", "round")


def _man(row: sqlite3.Row) -> Box:
    kind = "weak" if row["level"] >= WEAK else ""
    return Box(f"n{row['id']}", f"{row['name']}<br/>{row['rank'] or ''}", kind)


def _mermaid(ways: list[Way]) -> str:
    """One box per man however many ways he is in. The asked narration's own ways
    are the thick arrows."""
    nodes: dict[str, str] = {}
    arrows: dict[tuple[str, str], str] = {}
    for way in ways:
        for key, label, kind in way.boxes:
            shape = f'(["{label}"])' if kind in ("round", "gap") else f'["{label}"]'
            style = f":::{kind}" if kind in ("weak", "gap", "unknown") else ""
            nodes.setdefault(key, f"{key}{shape}{style}")
        for a, b in pairwise(way.boxes):
            # own ways come first and stay thick
            arrows.setdefault((a.key, b.key), "==>" if way.own else "-->")
    lines = ["flowchart TD", *nodes.values()]
    lines += [f"{a} {arrow} {b}" for (a, b), arrow in arrows.items()]
    return "\n".join(lines)


def _stored_ways(isnads: Isnads, narrators: dict[int, sqlite3.Row]) -> list[Way]:
    ways = []
    for n, chain in enumerate(isnads.shown()):
        boxes = [PROPHET]
        for position in reversed(range(len(chain.narrators))):
            man = narrators[chain.narrators[position]]
            if man["id"] in GAPS:
                boxes.append(Box(f"g{n}_{position}", man["name"], "gap"))
            else:
                boxes.append(_man(man))
        boxes.append(Box(chain.book, BOOK_TITLES[chain.book], "round"))
        ways.append(Way(boxes, chain.record == isnads.record))
    return ways


# ---------------------------------------------------------------- read from text

# The authors of our books in hadith-kg, by the `authors` field of `sunnah` and
# the `book` field of `hadith`. A book of another author is read without him.
AUTHORS = {
    "أحمد بن حنبل": 488,
    "الطبراني": 18570,
    "الدارمي": 4900,
    "الترمذي": 30371,
    "ابن بطة": 43983,
    "الآجري": 27715,
    "أبو بكر الخلال": 10524,
    "الشافعي": 6805,
    "عبد الله بن أحمد": 4657,
    "البخاري": 6817,
    "ابن أبي الدنيا": 23092,
    "ابن أبي زمنين": 57499,
    "ابن خزيمة": 28668,
    "ابن منده محمد بن إسحاق": 28679,
    "سفيان الثوري": 3436,
    "سفيان بن عيينة": 3443,
    "أبو داود": 3567,
    "عثمان بن سعيد الدارمي": 40841,
    "ضياء الدين المقدسي": 47715,
    "bukhari": 6817,
    "muslim": 7457,
    "abudawud": 3567,
    "tirmidhi": 30371,
    "nasai": 9880,
    "ibnmajah": 31013,
    "malik": 6659,
    "tabary": 28842,
}

TAFSIR_TITLES = {
    "tabary": "تفسير الطبري",
    "baghawy": "تفسير البغوي",
    "katheer": "تفسير ابن كثير",
    "saadi": "تفسير السعدي",
    "moyassar": "التفسير الميسر",
}

Lookup = Callable[[str, str], dict]


class Narration(NamedTuple):
    ids: str
    text: str
    title: str  # of its book
    author: int | None
    of_many: bool  # its record holds others too: the id alone does not name it


class Read(NamedTuple):
    """A narration, its isnad as read, and who each of its men is."""

    narration: Narration
    reading: Reading
    men: list[list[int | None]]  # parallel to reading.chains


def _collection(ids: str) -> str | None:
    """Which collection an id belongs to: the four spell theirs differently."""
    if "@" in ids:
        return "books"
    if re.fullmatch(r"\d+:\d+:\d+", ids):
        return "sunnah"
    if re.fullmatch(r"[a-z_]+:\d+:\d+", ids):
        return "tafsir"
    if re.fullmatch(r"[a-z]+:[\d.]+", ids):
        return "hadith"
    return None


def _passage(text: str, words: str) -> str | None:
    """The line of `text` from where the isnad that has `words` opens."""
    line, match = match_span(text, words, whole_line=True)
    if match == "fallback":
        return None
    span, _ = match_span(line, words)
    at = line.index(span)
    opening = " ".join(fold(span).split()[:4])
    men = _men()
    for start in links_in(line[:at]):
        # Words from the middle of an isnad, not from another narration's matn.
        if opening not in read(line[start:], men.words, men.known).matn:
            return line[start:]
    return line[at:]


def _narration(collection: str, payload: dict, words: str = "") -> Narration | None:
    """The one narration of a record. A record that holds many needs `words` of it."""
    text = clean_chunk(payload.get("text") or "")
    unit_type = payload.get("unit_type") or ""
    # New fc450 chunks: hadith/athar units are one narration; tafsir, book,
    # hadith_studies sections may contain several. Legacy sunnah pages had
    # `athar_number == -1`.
    many = (
        collection in ("tafsir", "books", "hadith_studies")
        or payload.get("athar_number") == -1
        or (collection in ("sunnah", "athar") and unit_type not in ("", "hadith", "athar"))
    )
    if many:
        text = _passage(text, words)
        if text is None:
            return None
    slug = payload.get("book") or payload.get("tafsir_book") or ""
    title = payload.get("book_name") or {**BOOK_TITLES, **TAFSIR_TITLES}.get(slug, slug)
    author = (
        AUTHORS.get(slug)
        or AUTHORS.get(payload.get("author") or "")
        or AUTHORS.get(payload.get("authors") or "")
    )
    return Narration(payload.get("ids") or payload.get("chunk_id") or "", text, title, author, many)


@lru_cache(None)
def _men() -> Men:
    return Men(_connect())


def _read(narration: Narration) -> Read | None:
    men = _men()
    reading = read(narration.text, men.words, men.known)
    found = [men.identify(chain, narration.author) for chain in reading.chains]
    # One name nobody knows, "سمعت فلانا يقول", is no isnad to draw.
    if all(chain == [None] for chain in found):
        return None
    return Read(narration, reading, found)


def _alike(a: str, b: str) -> float:
    """How much of the shorter text is in the longer one; 0 when that says little."""
    ours, theirs = (set(pairwise(text.split()[:60])) for text in (a, b))
    shared, short, long = len(ours & theirs), *sorted((len(ours), len(theirs)))
    if short < 4 or shared < long * 0.35:
        return 0.0
    return shared / short


def _other_ways(asked: Read) -> list[Read]:
    """The same words in our other records, each with an isnad of its own."""
    matn = asked.reading.matn
    if not _alike(matn, matn):
        return []
    try:
        records = retrieval.with_words(" ".join(matn.split()[:40]))
    except Exception:
        # A search outage must not cost the narration its own isnad.
        logger.warning("isnad_other_ways_failed", exc_info=True)
        return []
    found = []
    for collection, payload in records:
        narration = _narration(collection, payload)
        if narration is None or narration.ids == asked.narration.ids:
            continue
        other = _read(narration)
        if other and (alike := _alike(matn, other.reading.matn)) >= 0.6:
            found.append((alike, other))
    found.sort(key=lambda pair: -pair[0])
    return [other for _, other in found]


class _Drawer:
    """Turns narrations read from text into ways, one box per man across them all."""

    def __init__(self, db: sqlite3.Connection, reads: list[Read]) -> None:
        men = {man for one in reads for chain in one.men for man in chain if man}
        men |= {one.narration.author for one in reads if one.narration.author}
        self.rows = _rows(db, men)
        self.keys: dict[tuple, str] = {}

    def _key(self, *what) -> str:
        return self.keys.setdefault(what, f"u{len(self.keys)}")

    def way(self, one: Read, names: list[str], men: list[int | None], own: bool) -> Way:
        boxes = []
        if one.reading.marfu:
            boxes.append(PROPHET)
        elif not one.reading.whole:
            boxes.append(Box(self._key("rest", id(one)), "بقية السند في النص", "gap"))
        for name, man in reversed(list(zip(names, men))):
            above = boxes[-1].key if boxes else ""
            if man in GAPS or (man is None and unnamed(name)):
                boxes.append(
                    Box(self._key("gap", id(one), len(boxes)), written(name), "gap")
                )
            elif man:
                boxes.append(_man(self.rows[man]))
            else:
                # Two unknown men are one only if they have one name and one source.
                boxes.append(
                    Box(self._key(name_key(name), above), written(name), "unknown")
                )
        author = one.narration.author
        # A man who hands the author's book on stands before him, not after.
        if author and men[0] in _men().teachers(author) and author not in men:
            boxes.append(_man(self.rows[author]))
        title = re.sub(r'[\[\]"<>(){}]', " ", one.narration.title).strip()
        boxes.append(Box(self._key("book", title), title, "round"))
        return Way(boxes, own)


def _ways(db: sqlite3.Connection, asked: Read, others: list[Read]) -> list[Way]:
    drawer = _Drawer(db, [asked, *others])
    ways: list[Way] = []
    seen = set()
    for one in (asked, *others):
        for names, men in zip(one.reading.chains, one.men):
            way = drawer.way(one, names, men, one is asked)
            path = tuple(box.key for box in way.boxes)  # a book may repeat itself
            if path not in seen:
                seen.add(path)
                ways.append(way)
    return ways


def _find(ids: str, words: str, lookup: Lookup) -> Read | None:
    collection = _collection(ids)
    if collection is None:
        # New corpus chunk id (`book_id:fc450:index`): the collection is only
        # known from the SQLite row itself.
        payload = retrieval.by_any_id(ids)
        if not isinstance(payload, dict) or not payload or "error" in payload:
            return None
        collection = payload.get("collection") or ""
        if not collection:
            return None
    else:
        payload = lookup(collection, ids)
        if not isinstance(payload, dict) or not payload or "error" in payload:
            return None
    narration = _narration(collection, {**payload, "ids": payload.get("ids") or ids}, words)
    return narration and _read(narration)


# ------------------------------------------------------------- what others call


def draw(
    ids: str, words: str = "", lookup: Lookup | None = None
) -> tuple[str, dict] | None:
    """(Mermaid source, what it covers) of one narration; None when it has no isnad.

    `words` picks one narration out of a record that holds many (a tafsir, a page).
    """
    with closing(_connect()) as db:
        isnads = _load(db, ids)
        if isnads and isnads.chains:
            shown = isnads.shown()
            labels = {
                "shown": len(shown),
                "total": len(isnads.chains),
                "covers": " ".join(isnads.covers),
            }
            return _mermaid(_stored_ways(isnads, _narrators(db, shown))), labels
        asked = _find(ids, words, lookup or retrieval.by_id)
        if asked is None:
            return None
        ways = _ways(db, asked, _other_ways(asked))
        labels = {
            "shown": min(len(ways), MAX_CHAINS),
            "total": len(ways),
            "read": "text",
        }
        if asked.narration.of_many:
            labels["of"] = words
        return _mermaid(ways[:MAX_CHAINS]), labels


def _biographies(db: sqlite3.Connection, rows: list[sqlite3.Row]) -> list[dict]:
    query = "SELECT critic, said FROM sayings WHERE narrator = ?"
    return [
        {
            "name": row["name"],
            "full_name": row["full_name"],
            "death_year": row["death_year"],
            "rank": row["rank"],
            "sayings": [
                f"{s['critic']}: {s['said']}" for s in db.execute(query, (row["id"],))
            ],
        }
        for row in rows
    ]


def get_isnad(ids: str, words: str = "") -> dict | list[dict]:
    """أسانيد أي رواية، حديثًا كانت أو أثرًا، وطرقها، ورجال سندها وأقوال أئمة الجرح والتعديل فيهم.

    استخدمها عند السؤال عن سند رواية أو طرقها أو رواياتها الأخرى أو حال رجالها.

    Args:
        ids: قيمة `ids` كما وردت في نتيجة البحث، مثل "bukhari:1.0" أو "6:8216:12".
        words: كلمات من الرواية المقصودة، للتفسير والكتب والصفحات التي تجمع عدة روايات.
    """
    with closing(_connect()) as db:
        isnads = _load(db, ids)
        if isnads and isnads.chains:
            return _stored_answer(db, ids, isnads)
        asked = _find(ids, words, retrieval.by_id)
        if asked is None:
            return [{"error": f"لا يوجد سند مقروء في نص {ids}"}]
        return _read_answer(db, asked, _other_ways(asked))


def _read_answer(db: sqlite3.Connection, asked: Read, others: list[Read]) -> dict:
    rows = _rows(
        db,
        {man for one in (asked, *others) for chain in one.men for man in chain if man},
    )

    def chains(one: Read) -> list[list[str]]:
        return [
            [
                rows[man]["name"] if man and man not in GAPS else written(name)
                for name, man in zip(*way)
            ]
            for way in zip(one.reading.chains, one.men)
        ]

    own = dict.fromkeys(man for chain in asked.men for man in chain)
    return {
        "ids": asked.narration.ids,
        "read_from": "نص الرواية",
        "chains": chains(asked),
        "reaches_the_prophet": asked.reading.marfu,
        "isnad_read_whole": asked.reading.whole,
        "narrators": _biographies(
            db, [rows[man] for man in own if man and man not in GAPS]
        ),
        "not_recognised": list(
            dict.fromkeys(
                written(name)
                for way in zip(asked.reading.chains, asked.men)
                for name, man in zip(*way)
                if man is None and not unnamed(name)
            )
        ),
        "other_ways": [
            {
                "book": one.narration.title,
                "ids": one.narration.ids,
                "chains": chains(one),
            }
            for one in others[:MAX_CHAINS]
        ],
        "source": "تراجم الرجال من hadith-kg (مشروع الجامع)",
    }


def _stored_answer(db: sqlite3.Connection, ids: str, isnads: Isnads) -> dict:
    shown = isnads.shown()
    own = [chain for chain in shown if chain.record == isnads.record]
    narrators = _narrators(db, own)
    men = dict.fromkeys(
        man for chain in own for man in chain.narrators if man not in GAPS
    )
    books: dict[str, dict] = {}
    for chain in isnads.chains:
        book = books.setdefault(
            chain.book,
            {
                "title": BOOK_TITLES[chain.book],
                "ids": isnads.linked.get(chain.book, []),
                "chains": 0,
            },
        )
        book["chains"] += 1
    return {
        "ids": ids,
        "covers": isnads.covers,
        "chains": [
            [narrators[man]["name"] for man in chain.narrators] for chain in own
        ],
        "narrators": _biographies(db, [narrators[man] for man in men]),
        "books": list(books.values()),
        "chains_drawn": len(shown),
        "chains_known": len(isnads.chains),
        "source": "hadith-kg (مشروع الجامع)",
    }
