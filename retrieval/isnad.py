"""Who carried a hadith to us: its chains, their men, and the drawing of them.

Everything comes from `isnad.sqlite` (scripts/build_isnad_db.py), cut from
hadith-kg (CC-BY-4.0). The model never draws: it writes `<isnad id="bukhari:1.0"/>`
and citations.py puts `draw()` there, so no name in a graph can be invented.

A chain runs from the book's author up to the companion, as stored.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

from .retrieve import hadith_id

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
    db = sqlite3.connect(f"{DB.as_uri()}?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    return db


def _load(db: sqlite3.Connection, ids: str) -> Isnads | None:
    """None when the hadith is not linked; no chains when it is but has none."""
    book, _, number = ids.partition(":")
    try:
        ids = hadith_id(book, number)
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


def _narrators(db: sqlite3.Connection, chains: list[Chain]) -> dict[int, sqlite3.Row]:
    men = list({man for chain in chains for man in chain.narrators})
    marks = ",".join("?" * len(men))
    return {
        row["id"]: row
        for row in db.execute(f"SELECT * FROM narrators WHERE id IN ({marks})", men)
    }


def _mermaid(isnads: Isnads, narrators: dict[int, sqlite3.Row]) -> str:
    """The Prophet ﷺ at the top, the books at the bottom.

    One box per man however many chains he is in, one box per gap. The chains of
    the hadith asked about are the thick arrows.
    """
    nodes = {"p": 'p(["النبي ﷺ"])'}
    arrows: dict[tuple[str, str], str] = {}
    for n, chain in enumerate(isnads.shown()):
        path = ["p"]
        for position in reversed(range(len(chain.narrators))):
            man = narrators[chain.narrators[position]]
            if man["id"] in GAPS:
                key = f"g{n}_{position}"
                nodes[key] = f'{key}(["{man["name"]}"]):::gap'
            else:
                key = f"n{man['id']}"
                weak = ":::weak" if man["level"] >= WEAK else ""
                nodes[key] = f'{key}["{man["name"]}<br/>{man["rank"]}"]{weak}'
            path.append(key)
        nodes[chain.book] = f'{chain.book}(["{BOOK_TITLES[chain.book]}"])'
        path.append(chain.book)
        arrow = "==>" if chain.record == isnads.record else "-->"
        for step in pairwise(path):
            arrows.setdefault(step, arrow)  # own chains come first and stay thick
    lines = ["flowchart TD", *nodes.values()]
    lines += [f"{a} {arrow} {b}" for (a, b), arrow in arrows.items()]
    return "\n".join(lines)


def draw(ids: str) -> tuple[str, dict] | None:
    """(Mermaid source, what it covers) of one hadith; None when we know of no chain."""
    with closing(_connect()) as db:
        isnads = _load(db, ids)
        if isnads is None or not isnads.chains:
            return None
        shown = isnads.shown()
        labels = {
            "shown": len(shown),
            "total": len(isnads.chains),
            "covers": " ".join(isnads.covers),
        }
        return _mermaid(isnads, _narrators(db, shown)), labels


def get_isnad(ids: str) -> dict | list[dict]:
    """أسانيد حديث وطرقه في الكتب التسعة، ورجال سنده وأقوال أئمة الجرح والتعديل فيهم.

    استخدمها عند السؤال عن سند حديث أو طرقه أو رواياته الأخرى أو حال رجاله.

    Args:
        ids: قيمة `ids` للحديث كما وردت في نتيجة البحث، مثل "bukhari:1.0".
    """
    with closing(_connect()) as db:
        isnads = _load(db, ids)
        if isnads is None:
            return [{"error": f"لا توجد أسانيد مرتبطة بالحديث {ids}"}]
        if not isnads.chains:
            return [{"error": f"{ids} موقوف أو مقطوع، ولا توجد له سلسلة إسناد مخزّنة"}]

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
            "narrators": [
                {
                    "name": narrators[man]["name"],
                    "full_name": narrators[man]["full_name"],
                    "death_year": narrators[man]["death_year"],
                    "rank": narrators[man]["rank"],
                    "sayings": [
                        f"{row['critic']}: {row['said']}"
                        for row in db.execute(
                            "SELECT critic, said FROM sayings WHERE narrator = ?",
                            (man,),
                        )
                    ],
                }
                for man in men
            ],
            "books": list(books.values()),
            "chains_drawn": len(shown),
            "chains_known": len(isnads.chains),
            "source": "hadith-kg (مشروع الجامع)",
        }
