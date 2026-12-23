"""What must hold for every isnad we show, checked on the file we ship."""

import csv
import json
import re
import sqlite3
from itertools import pairwise
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.isnad import router as isnad_router
from api.tool_presenter import describe_result
from retrieval import isnad
from retrieval.citations import CitationRenderer, CitationStream
from telegram_bot.app.backend import _plain

ISNAD_LINKS = Path(isnad.__file__).with_name("isnad_links.csv")


@pytest.fixture(scope="module")
def db():
    return sqlite3.connect(isnad.DB)


@pytest.fixture(scope="module")
def sample(db):
    """Every 40th hadith that has chains."""
    query = (
        "SELECT ids FROM links WHERE record IN (SELECT id FROM records) ORDER BY ids"
    )
    return [row[0] for row in db.execute(query)][::40]


def renderer():
    return CitationRenderer(lookup=lambda collection, ids: None)


def arrows(source: str) -> set[tuple[str, str]]:
    return set(re.findall(r"^(\w+) [-=]+> (\w+)$", source, re.MULTILINE))


def test_the_database_is_built_from_the_committed_links(db):
    with open(ISNAD_LINKS, encoding="utf-8", newline="") as f:
        links = {(row["ids"], int(row["kg_id"])) for row in csv.DictReader(f)}
    assert set(db.execute("SELECT ids, record FROM links")) == links


def test_every_arrow_is_a_transmission_stored_for_this_hadith(db, sample):
    for ids in sample:
        source, _ = isnad.draw(ids)
        stored = set()
        for book, narrators in db.execute(
            "SELECT r.book, narrators FROM chains JOIN records r ON r.id = record "
            "JOIN records asked ON asked.passage = r.passage "
            "WHERE asked.id = (SELECT record FROM links WHERE ids = ?)",
            (ids,),
        ):
            path = ["p", *(f"n{man}" for man in reversed(json.loads(narrators))), book]
            stored |= set(pairwise(path))
        drawn = {step for step in arrows(source) if not any(k[0] == "g" for k in step)}
        assert drawn <= stored, ids


def test_every_drawing_shows_the_hadiths_own_chain_and_says_how_many_are_left(sample):
    for ids in sample:
        source, labels = isnad.draw(ids)
        assert f"==> {ids.partition(':')[0]}\n" in source + "\n", ids
        assert 1 <= labels["shown"] <= min(labels["total"], isnad.MAX_CHAINS)


def test_two_gaps_are_never_one_man(db):
    # Several of its chains break off between Ibn Sirin and Imran. The dataset
    # writes one id for every such hole, and each must get its own box.
    ids = "abudawud:1008.0"
    drawn = isnad.MAX_CHAINS
    holes = [
        man
        for (narrators,) in db.execute(
            "SELECT narrators FROM chains JOIN links USING (record) "
            "WHERE ids = ? ORDER BY n LIMIT ?",
            (ids, drawn),
        )
        for man in json.loads(narrators)
        if man in isnad.GAPS
    ]
    assert len(holes) > len(set(holes))
    assert isnad.draw(ids)[0].count(":::gap") == len(holes)


@pytest.mark.parametrize(
    "ids", ["bukhari:999999.0", "nawawi:1.0", "bukhari", "bukhari:x", ""]
)
def test_an_unknown_hadith_has_no_drawing(ids):
    assert isnad.draw(ids) is None
    assert "error" in isnad.get_isnad(ids)[0]
    assert renderer().render(f'<isnad id="{ids}">x</isnad>') == ("x", [])


def test_a_linked_hadith_without_chains_says_so(db):
    ids = db.execute(
        "SELECT ids FROM links WHERE record NOT IN (SELECT id FROM records)"
    ).fetchone()[0]
    assert "موقوف" in isnad.get_isnad(ids)[0]["error"]
    assert isnad.draw(ids) is None


def test_what_the_model_writes_inside_the_tag_is_never_drawn():
    text, cards = renderer().render(
        '<isnad id="bukhari:1.0">flowchart TD\na --> فلان</isnad>'
    )
    assert "فلان" not in text
    assert cards[0]["text"] == isnad.draw("bukhari:1.0")[0]


def test_the_streamed_drawing_is_the_saved_one_and_a_block_of_its_own():
    answer = 'هذه طرقه: <isnad id="bukhari:1.0"/> والله أعلم'
    stream = CitationStream(renderer())
    streamed = "".join(stream.feed(char)[0] for char in answer) + stream.flush()
    assert streamed == renderer().render(answer)[0]
    block = streamed[streamed.index("<isnad") : streamed.index("</isnad>")]
    assert "\n\n<isnad" in streamed and "</isnad>\n\n" in streamed
    assert "\n\n" not in block  # a blank line inside would cut the block in two


def test_the_bot_drops_the_drawing_and_keeps_the_words():
    text = renderer().render('قبل <isnad id="bukhari:1.0"/> بعد')[0]
    assert _plain(text).split() == ["قبل", "بعد"]


def test_the_tool_names_the_men_of_the_chain_and_who_spoke_of_them():
    result = isnad.get_isnad("bukhari:1.0")
    assert result["chains"][0][1] == "الحميدي عبد الله بن الزبير"
    assert result["chains"][0][-1] == "عمر بن الخطاب العدوي"
    humaydi = result["narrators"][1]
    assert humaydi["death_year"] == 219
    assert "أبو عبد الله الحاكم: ثقة مأمون" in " ".join(humaydi["sayings"])
    assert result["chains_known"] == sum(b["chains"] for b in result["books"])
    assert describe_result("get_isnad", result, 5)["summary"] == "28 طريقًا"


def test_the_endpoint_gives_the_drawing_and_404s_without_one():
    app = FastAPI()
    app.include_router(isnad_router)
    client = TestClient(app)
    source, labels = isnad.draw("bukhari:1")
    assert client.get("/isnad", params={"ids": "bukhari:1"}).json() == {
        "source": source,
        **labels,
    }
    assert client.get("/isnad", params={"ids": "nawawi:1"}).status_code == 404
