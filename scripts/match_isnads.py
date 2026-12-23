"""Link our hadiths to the same hadiths in hadith-kg, whose isnads we want to show.

    python -m scripts.match_isnads hadith-kg.db editions/ retrieval/isnad_links.csv

`hadith-kg.db` is huggingface.co/datasets/emadjumaah/hadith-kg (CC-BY-4.0) and
`editions/` holds the `ara-<book>.json` files of fawazahmed0/hadith-api, the
source of our hadith texts and numbers.

Numbers cannot be joined: the two number differently, and an off-by-one shows a
real isnad under the wrong hadith. So a link needs the text (isnad and matn) to
match AND to sit where its neighbours sit in the book. The second condition is
what separates a hadith from its repeats elsewhere in the same book. Anything
else is left out: "no chains found" is a correct answer, a wrong chain is not.
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

# Ours -> hadith-kg book id. nawawi, qudsi and dehlawi are selections without
# isnads of their own, so they have no counterpart.
BOOKS = {
    "bukhari": 1,
    "muslim": 2,
    "tirmidhi": 3,
    "abudawud": 4,
    "nasai": 5,
    "ibnmajah": 6,
    "malik": 8,
}

STRONG = 0.85  # both texts contain each other: a fixed point of the alignment
ACCEPT = 0.80  # share of our text found in theirs (theirs may merge several of ours)
SLACK = 3  # how far outside its neighbours a hadith may sit
MIN_PAIRS = 6  # shorter texts ("بمثله") match anything
TIE = 0.05  # two places this close in score are a guess

_FOLD = str.maketrans("أإآٱىةؤئ", "اااايهوي")
_MARKS = re.compile(r"<[^>]+>|[\u0610-\u061a\u064b-\u065f\u0670\u0640\u06d6-\u06ed]")
_NOT_LETTERS = re.compile(r"[^\u0621-\u064a]+")
# The two editions disagree on these, and they say nothing about which hadith it is.
_NOISE = frozenset(
    "حدثنا وحدثنا حدثني وحدثني اخبرنا واخبرنا اخبرني واخبرني انبانا ثنا نا انا "
    "قال قالا قالوا وقال يقول قالت ح وح رضي الله تعالي عنه عنها عنهما عنهم "
    "صلي عليه وسلم يعني ان انه".split()
)


def pairs(text: str) -> frozenset[tuple[str, str]]:
    """Adjacent word pairs of the text, without tashkeel, spelling or isnad verbs."""
    words = _NOT_LETTERS.sub(" ", _MARKS.sub("", text).translate(_FOLD)).split()
    words = ["بن" if w == "ابن" else w for w in words if w not in _NOISE]
    return frozenset(pairwise(words))


def _rising(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Longest run of (ours, theirs) points in the same order in both books."""
    tails: list[int] = []
    at: list[int] = []
    back: list[int] = []
    for i, (_, theirs) in enumerate(points):
        k = bisect_right(tails, theirs)
        back.append(at[k - 1] if k else -1)
        tails[k : k + 1] = [theirs]
        at[k : k + 1] = [i]
    run, i = [], at[-1] if at else -1
    while i >= 0:
        run.append(points[i])
        i = back[i]
    return run[::-1]


def match(ours: list[str], theirs: list[str]) -> list[int | None]:
    """For each of our texts, the index of the same hadith in theirs, or None."""
    a, b = [pairs(t) for t in ours], [pairs(t) for t in theirs]
    where = defaultdict(list)
    for i, found in enumerate(b):
        for pair in found:
            where[pair].append(i)

    def candidates(mine):
        hits = Counter()
        for pair in mine:
            if len(where[pair]) < 600:  # "عن أبي" is everywhere
                hits.update(where[pair])
        for i, _ in hits.most_common(40):
            shared = len(mine & b[i])
            yield shared / len(mine), shared / len(b[i]), i

    scored = [sorted(candidates(m), key=lambda c: -(c[0] + c[1])) for m in a]
    fixed = _rising(
        [(j, c[0][2]) for j, c in enumerate(scored) if c and min(c[0][:2]) >= STRONG]
    )
    keys = [j for j, _ in fixed]

    result: list[int | None] = []
    for j, cands in enumerate(scored):
        left, right = bisect_left(keys, j) - 1, bisect_right(keys, j)
        low = fixed[left][1] if left >= 0 else 0
        high = fixed[right][1] if right < len(fixed) else len(b) - 1
        near = [
            c for c in cands if c[0] >= ACCEPT and low - SLACK <= c[2] <= high + SLACK
        ]
        near.sort(key=lambda c: -(c[0] + c[1]))
        if len(a[j]) < MIN_PAIRS or not near:
            result.append(None)
        elif len(near) > 1 and sum(near[0][:2]) - sum(near[1][:2]) < TIE:
            result.append(None)
        else:
            result.append(near[0][2])
    return result


def main(kg_path: str, editions: str, out: str) -> None:
    kg = sqlite3.connect(f"file:{kg_path}?mode=ro", uri=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["ids", "kg_id", "kg_number"])
        for book, book_id in BOOKS.items():
            path = Path(editions) / f"ara-{book}.json"
            ours = json.loads(path.read_text(encoding="utf-8"))["hadiths"]
            theirs = kg.execute(
                "SELECT id, no_inbook, nass FROM hadiths WHERE book_id = ? "
                "ORDER BY no_inbook, id",
                (book_id,),
            ).fetchall()
            found = match([h["text"] for h in ours], [t[2] for t in theirs])
            for hadith, i in zip(ours, found):
                if i is not None:
                    # Same spelling as retrieval.retrieve.hadith_id().
                    ids = f"{book}:{float(hadith['hadithnumber'])}"
                    writer.writerow([ids, theirs[i][0], theirs[i][1]])
            texts = sum(1 for h in ours if h["text"].strip())
            linked = sum(i is not None for i in found)
            print(f"{book}: {linked}/{texts} linked ({linked / texts:.1%})")


if __name__ == "__main__":
    main(*sys.argv[1:4])
