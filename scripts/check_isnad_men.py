"""How often `retrieval/isnad_men.py` names the right man, on books it never saw.

    python -m scripts.check_isnad_men hadith-kg.db

Leaves ten books like the ones in our `sunnah` collection out of the counts,
reads the isnads of a sample of their hadiths from the text, and compares each
man named with the men hadith-kg stores for that hadith.
"""

from __future__ import annotations

import random
import sqlite3
import sys

from retrieval.isnad_men import Men
from retrieval.isnad_reader import read
from scripts.build_isnad_db import SCHEMA, add_counts, learn

# الشريعة، الإبانة، السنة للخلال، الزهد لأحمد، الأدب المفرد، الزهد لأبي داود، وكتب ابن أبي الدنيا
LEFT_OUT = frozenset({180, 184, 179, 332, 335, 337, 343, 359, 361, 414})
SAMPLE = 1500


def main(kg_path: str) -> None:
    kg = sqlite3.connect(f"file:{kg_path}?mode=ro", uri=True)
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA)
    db.executemany(
        "INSERT INTO narrators VALUES (?, '', '', '', 0, 0, 0, 0, 0)",
        kg.execute("SELECT id FROM rawis"),
    )
    add_counts(db, *learn(kg, without=LEFT_OUT))
    men = Men(db)

    marks = ",".join(map(str, LEFT_OUT))
    hadiths = kg.execute(
        f"SELECT id, nass FROM hadiths WHERE book_id IN ({marks}) AND id IN "
        "(SELECT hadith_id FROM sanads) ORDER BY id"
    ).fetchall()
    read_one = seen = named = right = 0
    sample = random.Random(2).sample(hadiths, SAMPLE)
    for record, text in sample:
        stored = kg.execute(
            "SELECT rawi_id, pos FROM sanad_rawis JOIN sanads ON id = sanad_id "
            "WHERE hadith_id = ?",
            (record,),
        ).fetchall()
        author = next(man for man, pos in stored if pos == 0)
        theirs = {man for man, pos in stored if pos}
        reading = read(text, men.words, men.known)
        read_one += bool(reading.chains)
        for chain in reading.chains:
            found = men.identify(chain, author)
            seen += len(found)
            named += sum(man is not None for man in found)
            right += sum(man in theirs for man in found if man is not None)
    print(f"isnad read: {read_one}/{SAMPLE} ({read_one / SAMPLE:.1%})")
    print(f"men named: {named}/{seen} ({named / seen:.1%})")
    print(f"named right: {right}/{named} ({right / named:.1%})")


if __name__ == "__main__":
    main(sys.argv[1])
