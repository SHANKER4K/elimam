"""Cut the isnads of our hadiths out of hadith-kg, small enough to ship in git.

    python -m scripts.build_isnad_db hadith-kg.db retrieval/isnad_links.csv retrieval/isnad.sqlite

hadith-kg is 1.6 GB. The Imam needs two things of it: the other narrations of a
hadith we have, in the nine books (الكتب التسعة), read by `retrieval/isnad.py`;
and, for any other text, how each man is written and who heard from whom, so that
`retrieval/isnad_men.py` can tell which Sufyan an isnad means.
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from retrieval.isnad_reader import RELATIVES, name_in_table
from scripts.match_isnads import BOOKS

# The six and the Muwatta are linked to our hadiths; these two are not in our
# index, but a hadith's other narrations are often there.
NINE_BOOKS = BOOKS | {"darimi": 7, "ahmad": 9}

# Not a critic: the dataset files its own remarks under this "scholar".
EDITOR_NOTES = 1472

SCHEMA = """
-- ours -> the hadith-kg record that holds it; a record may hold several of ours
CREATE TABLE links (ids TEXT PRIMARY KEY, record INTEGER NOT NULL) WITHOUT ROWID;
-- records with the same passage are narrations of one hadith
CREATE TABLE records (id INTEGER PRIMARY KEY, passage INTEGER NOT NULL, book TEXT NOT NULL);
-- narrators: JSON list of ids, from the book's author up to the companion
CREATE TABLE chains (record INTEGER, n INTEGER, narrators TEXT NOT NULL,
                     PRIMARY KEY (record, n)) WITHOUT ROWID;
-- rank: his grade in words; level: 1 companion, 2-4 accepted, 8 weak, 12 liar
-- written, takes, gives: his totals in `names` and, as student and teacher, in `heard`
CREATE TABLE narrators (id INTEGER PRIMARY KEY, name TEXT NOT NULL, full_name TEXT,
                        rank TEXT, level INTEGER, death_year INTEGER,
                        written INTEGER, takes INTEGER, gives INTEGER);
CREATE TABLE sayings (narrator INTEGER, critic TEXT, said TEXT,
                      PRIMARY KEY (narrator, critic, said)) WITHOUT ROWID;
-- how often he is written so, in the isnads of all the books of hadith-kg
CREATE TABLE names (name TEXT, narrator INTEGER, n INTEGER,
                    PRIMARY KEY (name, narrator)) WITHOUT ROWID;
CREATE TABLE words (word TEXT PRIMARY KEY) WITHOUT ROWID;
-- how often he takes it from this teacher
CREATE TABLE heard (student INTEGER, teacher INTEGER, n INTEGER,
                    PRIMARY KEY (student, teacher)) WITHOUT ROWID;
-- whom he means by "my father", "his grandfather"
CREATE TABLE relatives (student INTEGER, word TEXT, narrator INTEGER, n INTEGER,
                        PRIMARY KEY (student, word, narrator)) WITHOUT ROWID;
"""


SCHEMA_TABLES = re.findall(r"CREATE TABLE (\w+)", SCHEMA)


def flat(counts: Counter):
    return ((*key, n) for key, n in counts.items())


def learn(kg: sqlite3.Connection, without: frozenset[int] = frozenset()):
    """What all the books say of names and teachers, except the books in `without`."""
    skip = {
        record
        for record, book in kg.execute("SELECT id, book_id FROM hadiths")
        if book in without
    }
    heard: Counter = Counter()
    for student, teacher, record in kg.execute(
        "SELECT s.rawi_id, t.rawi_id, hadith_id FROM sanad_rawis s "
        "JOIN sanad_rawis t ON t.sanad_id = s.sanad_id AND t.pos = s.pos + 1 "
        "JOIN sanads ON sanads.id = s.sanad_id"
    ):
        if record not in skip:
            heard[student, teacher] += 1

    people = {man for (man,) in kg.execute("SELECT id FROM rawis")}  # a few are missing
    in_table = lru_cache(None)(name_in_table)
    names: Counter = Counter()
    relatives: Counter = Counter()
    last = (None, None)
    for record, narrator, written in kg.execute(
        "SELECT hadith_id, rawi_id, substr(nass, start + 1, end - start) "
        "FROM hadith_rawis JOIN hadiths ON hadiths.id = hadith_id "
        "ORDER BY hadith_id, seq"
    ):
        student = last[1] if last[0] == record else None
        last = (record, narrator)
        name = in_table(written)
        if narrator not in people or not name or record in skip:
            continue
        if name not in RELATIVES:
            names[name, narrator] += 1
        elif (student, narrator) in heard:
            relatives[student, name, narrator] += 1

    seen: Counter = Counter()
    for (name, _), n in names.items():
        for word in name.split():
            seen[word] += n
    # name_key() folds the cases of these three into one; a text has them all
    cases = {"ابن", "ابي", "ابا"}
    words = {word for word, n in seen.items() if n > 1} | RELATIVES | cases
    return names, words, heard, relatives


def build(kg_path: str, links_path: str, out_path: str) -> None:
    kg = sqlite3.connect(f"file:{kg_path}?mode=ro", uri=True)
    with open(links_path, encoding="utf-8", newline="") as f:
        links = [(row["ids"], int(row["kg_id"])) for row in csv.DictReader(f)]

    slug = {number: name for name, number in NINE_BOOKS.items()}
    marks = ",".join("?" * len(slug))
    records = {
        rid: (passage, slug[book])
        for rid, passage, book in kg.execute(
            f"SELECT id, group_id, book_id FROM hadiths WHERE book_id IN ({marks})",
            list(slug),
        )
    }
    sanads = {
        sid: record
        for sid, record in kg.execute("SELECT id, hadith_id FROM sanads")
        if record in records
    }
    # A mawquf or maqtu record has no chains there, and no passage either: it
    # must drop out here, or every such record would count as one hadith.
    with_chains = set(sanads.values())
    ours = {records[record][0] for _, record in links if record in with_chains}
    records = {
        rid: r for rid, r in records.items() if rid in with_chains and r[0] in ours
    }

    chains = defaultdict(list)
    for sid, narrator in kg.execute(
        "SELECT sanad_id, rawi_id FROM sanad_rawis ORDER BY sanad_id, pos"
    ):
        if sanads.get(sid) in records:
            chains[sid].append(narrator)
    of_record = defaultdict(list)
    for sid in sorted(chains):
        of_record[sanads[sid]].append(chains[sid])
    names, words, heard, relatives = learn(kg)
    men = {narrator for chain in chains.values() for narrator in chain}
    men |= {narrator for _, narrator in names} | {man for pair in heard for man in pair}

    Path(out_path).unlink(missing_ok=True)
    db = sqlite3.connect(out_path)
    db.executescript(SCHEMA)
    db.executemany("INSERT INTO links VALUES (?, ?)", links)
    db.executemany(
        "INSERT INTO records VALUES (?, ?, ?)",
        ((rid, *r) for rid, r in records.items()),
    )
    db.executemany(
        "INSERT INTO chains VALUES (?, ?, ?)",
        (
            (record, n, json.dumps(chain, separators=(",", ":")))
            for record, of in of_record.items()
            for n, chain in enumerate(of)
        ),
    )
    db.executemany(
        "INSERT INTO narrators VALUES (?, ?, ?, ?, ?, ?, 0, 0, 0)",
        (
            row
            for row in kg.execute(
                "SELECT id, coalesce(nickname, name), name, rank, rank_no, death_year "
                "FROM rawis"
            )
            if row[0] in men
        ),
    )
    db.executemany(
        "INSERT OR IGNORE INTO sayings VALUES (?, ?, ?)",
        (
            # the dataset misspells the critic it quotes most
            (narrator, critic.replace("العسقلاتي", "العسقلاني"), " ".join(said.split()))
            for narrator, critic, said in kg.execute(
                "SELECT rawi_id, shuhra, qawl FROM aqwal JOIN alems ON alems.id = alem_id "
                "WHERE alem_id != ?",
                (EDITOR_NOTES,),
            )
            if narrator in men and said.strip()
        ),
    )
    add_counts(db, names, words, heard, relatives)
    db.execute("CREATE INDEX records_passage ON records (passage)")
    db.commit()
    db.execute("VACUUM")
    for table in SCHEMA_TABLES:
        print(table, db.execute(f"SELECT count(*) FROM {table}").fetchone()[0])
    db.close()


def add_counts(db: sqlite3.Connection, names, words, heard, relatives) -> None:
    totals = [Counter(), Counter(), Counter()]
    for (_, man), n in names.items():
        totals[0][man] += n
    for (student, teacher), n in heard.items():
        totals[1][student] += n
        totals[2][teacher] += n
    db.executemany(
        "UPDATE narrators SET written = ?, takes = ?, gives = ? WHERE id = ?",
        [
            (*(total[man] for total in totals), man)
            for (man,) in db.execute("SELECT id FROM narrators").fetchall()
        ],
    )
    db.executemany("INSERT INTO names VALUES (?, ?, ?)", flat(names))
    db.executemany("INSERT INTO words VALUES (?)", ((word,) for word in words))
    db.executemany("INSERT INTO heard VALUES (?, ?, ?)", flat(heard))
    db.executemany("INSERT INTO relatives VALUES (?, ?, ?, ?)", flat(relatives))


if __name__ == "__main__":
    build(*sys.argv[1:])
