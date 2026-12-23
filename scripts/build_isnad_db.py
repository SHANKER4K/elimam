"""Cut the isnads of our hadiths out of hadith-kg, small enough to ship in git.

    python -m scripts.build_isnad_db hadith-kg.db retrieval/isnad_links.csv retrieval/isnad.sqlite

hadith-kg is 1.6 GB and covers 79 books. The Imam needs the other narrations of
a hadith we have, in the nine books (الكتب التسعة), and the men who carried
them: about 78 thousand chains and 8 MB. `retrieval/isnad.py` is the only reader.
"""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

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
CREATE TABLE narrators (id INTEGER PRIMARY KEY, name TEXT NOT NULL, full_name TEXT,
                        rank TEXT, level INTEGER, death_year INTEGER);
CREATE TABLE sayings (narrator INTEGER, critic TEXT, said TEXT,
                      PRIMARY KEY (narrator, critic, said)) WITHOUT ROWID;
"""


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
    men = {narrator for chain in chains.values() for narrator in chain}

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
        "INSERT INTO narrators VALUES (?, ?, ?, ?, ?, ?)",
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
    db.execute("CREATE INDEX records_passage ON records (passage)")
    db.commit()
    db.execute("VACUUM")
    for table in ("links", "records", "chains", "narrators", "sayings"):
        print(table, db.execute(f"SELECT count(*) FROM {table}").fetchone()[0])
    db.close()


if __name__ == "__main__":
    build(*sys.argv[1:])
