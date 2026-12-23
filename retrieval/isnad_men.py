"""Who the men of an isnad are, from how their names are written and who heard whom.

"سفيان" alone may be two dozen men, but after وكيع and before الأعمش he is one.
Each man is weighed by how often he is written so and how often his neighbours
take from each other in hadith-kg (tables names, heard, relatives of
`isnad.sqlite`), over the whole chain at once: forward-backward on a hidden
Markov chain whose hidden states are the men.

Below SURE he stays a name without a grade: an unnamed doubt is worse than none.
On ten books left out of the counts, 98% of the men named this way were the men
of the stored chain (python -m scripts.check_isnad_men).
"""

from __future__ import annotations

import sqlite3
import threading
from collections import defaultdict
from collections.abc import Iterator
from functools import cached_property, lru_cache

from .isnad_reader import RELATIVES, name_key

SURE = 0.95

# The hidden states: a narrator id, NOBODY (not in the data) or BOOK (before the
# first man: the author's book reached us through one of his students).
NOBODY = None
BOOK = "book"

AS_NOBODY = 1e-3  # how likely an unknown man is written any given short way
AS_NOBODY_IN_FULL = 1e-5  # the same with his father's name: "عمر بن عبد العزيز"
TO_NOBODY = 0.03  # how likely the next man is unknown
ANY_TEACHER = 0.005  # how likely he is one this student is not recorded with
KEEP = 60  # men kept at each step; the rest are too unlikely to matter

_TIED = frozenset({"بن", "ابو", "ابي", "عبد", "بنت", "ام", "مولي"})


def _forms(name: str) -> Iterator[str]:
    """The name, then less and less of it: no accusative, kunya, nisba, grandfather."""
    words = name.split()
    yield name
    if words and words[0].endswith("ا") and len(words[0]) > 3:
        yield " ".join([words[0][:-1], *words[1:]])
    if len(words) > 3 and words[0] == "ابو":
        yield " ".join(words[2:])
    while len(words) > 3:
        if words[-2] not in _TIED:
            words = words[:-1]
        elif words[-2] == "بن" and len(words) > 4:
            words = words[:-2]
        else:
            return
        yield " ".join(words)
        if len(words) > 4 and words[0] == "ابو":
            yield " ".join(words[2:])


class Men:
    """Reads `isnad.sqlite`, remembering what it asked. One per process."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db
        self.lock = threading.Lock()
        self.words = _Column(self, "words", "word")
        self.known = _Column(self, "names", "name")

    def ask(self, query: str, args: tuple = ()) -> list:
        """Requests share the connection, and two at once would read each other's rows."""
        with self.lock:
            return self.db.execute(query, args).fetchall()

    @cached_property
    def _all(self) -> int:
        return self.ask("SELECT sum(gives) FROM narrators")[0][0]

    @lru_cache(8192)
    def _totals(self, man: int) -> tuple[int, int, int]:
        """(times written, taken from a teacher, given to a student)."""
        query = "SELECT written, takes, gives FROM narrators WHERE id = ?"
        return tuple(self.ask(query, (man,))[0])

    @lru_cache(8192)
    def teachers(self, student: int) -> dict[int, int]:
        query = "SELECT teacher, n FROM heard WHERE student = ?"
        return {row[0]: row[1] for row in self.ask(query, (student,))}

    def _relative(self, student, word: str) -> dict[int, int]:
        rows = self.ask(
            "SELECT narrator, n FROM relatives WHERE student = ? AND word = ?",
            (student, word),
        )
        return {row[0]: row[1] for row in rows}

    def _next(self, student, teacher, author) -> float:
        """P(the next man is `teacher` | this one is `student`)."""
        if teacher is NOBODY:
            return TO_NOBODY
        anyone = (self._totals(teacher)[2] + 0.1) / self._all
        if student is NOBODY:
            return anyone
        if student == BOOK:
            of_author = self.teachers(teacher).get(author, 0)
            return 0.3 * (teacher == author) + 0.7 * of_author / (
                self._totals(author)[2] + 1
            )
        taken = self.teachers(student).get(teacher, 0)
        return 0.97 * taken / (self._totals(student)[1] + 1) + ANY_TEACHER * anyone

    def _step(self, name: str, before: dict, author) -> dict[tuple, float]:
        """(this man, the next one) -> weight, for every man `name` can be."""
        key = name_key(name)
        if key in RELATIVES:
            links = {(student, NOBODY): TO_NOBODY * AS_NOBODY for student in before}
            for student in before:
                if student in (NOBODY, BOOK):
                    continue
                own = self._relative(student, key)
                for man, n in own.items():
                    links[student, man] = 0.5 * n / sum(own.values())
            return links
        form = next((form for form in _forms(key) if form in self.known), "")
        rows = self.ask("SELECT narrator, n FROM names WHERE name = ?", (form,))
        written = {row[0]: row[1] / (self._totals(row[0])[0] + 1) for row in rows}
        in_full = "بن" in key.split()[1:-1]
        written[NOBODY] = AS_NOBODY_IN_FULL if in_full else AS_NOBODY
        return {
            (student, man): self._next(student, man, author) * weight
            for man, weight in written.items()
            for student in before
        }

    def identify(self, chain: list[str], author: int | None) -> list[int | None]:
        """The narrator id of each man of `chain`, None where it is not sure."""
        before = {author: 0.6, BOOK: 0.3, NOBODY: 0.1} if author else {NOBODY: 1.0}
        forward, steps = [], []
        for name in chain:
            step = self._step(name, before, author)
            here: dict = defaultdict(float)
            for (student, man), weight in step.items():
                here[man] += before[student] * weight
            best = sorted(here.items(), key=lambda pair: -pair[1])[:KEEP]
            total = sum(weight for _, weight in best)
            before = {man: weight / total for man, weight in best}
            forward.append(before)
            steps.append(step)

        found: list[int | None] = []
        after = dict.fromkeys(forward[-1], 1.0)
        for n in reversed(range(len(chain))):
            chance = {man: p * after.get(man, 0.0) for man, p in forward[n].items()}
            man = max(chance, key=chance.get)
            found.append(man if chance[man] >= SURE * sum(chance.values()) else None)
            earlier: dict = defaultdict(float)
            for (student, teacher), weight in steps[n].items():
                earlier[student] += weight * after.get(teacher, 0.0)
            total = sum(earlier.values())
            after = {student: weight / total for student, weight in earlier.items()}
        return found[::-1]


class _Column:
    """`word in column`, asked of the database once per word."""

    def __init__(self, men: Men, table: str, column: str) -> None:
        query = f"SELECT 1 FROM {table} WHERE {column} = ? LIMIT 1"
        self.has = lru_cache(65536)(lambda value: bool(men.ask(query, (value,))))

    def __contains__(self, value: str) -> bool:
        return value in RELATIVES or self.has(value)
