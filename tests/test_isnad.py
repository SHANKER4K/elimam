"""What must hold for every isnad we show, checked on the file we ship."""

import csv
import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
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


def athar(ids: str, text: str, book: str = "الشريعة للآجري", author: str = "الآجري"):
    return {"ids": ids, "text": text, "book_name": book, "authors": author}


# مواضعها في كتبنا: الصمت لابن أبي الدنيا، والإبانة لابن بطة (ثلاثة)، وتفسير الطبري
UMAR = athar(
    "6:13039:159",
    "١٦١ - حَدَّثَنَا إِسْحَاقُ بْنُ إِبْرَاهِيمَ، حَدَّثَنَا حَمَّادُ بْنُ زَيْدٍ، عَنْ يَحْيَى بْنِ سَعِيدٍ، "
    "قَالَ: قَالَ عُمَرُ بْنُ عَبْدِ الْعَزِيزِ ﵀: «مَنْ جَعَلَ دِينَهُ غَرَضًا لِلْخُصُومَاتِ أَكْثَرَ التَّنَقُّلَ» <<166>>",
    "الصمت وآداب اللسان",
    "ابن أبي الدنيا",
)
UMAR_AGAIN = athar(
    "1:8206:595",
    "٥٧٧ - حدثنا أبو الحسين إسحاق بن أحمد الكاذي قال: حدثنا عبد الله بن أحمد , قال: حدثني أبي قال: "
    "حدثنا إسماعيل , عن يونس , قال: نبئت أن عمر بن عبد العزيز , قال: "
    "«من جعل دينه غرضا للخصومات أكثر التنقل» <<602>>",
    "الإبانة الكبرى - ابن بطة",
    "ابن بطة",
)
NOT_UMAR = athar(
    "1:8206:596",
    "حدثنا أبو حفص عمر بن محمد بن رجاء قال: حدثنا وكيع عن سفيان قال: "
    "«من جعل دينه غرضا للدنيا ضاع عمره ولم ينفعه علمه يوم القيامة»",
)
TABARI = {
    "ids": "tabary:5:44",
    "tafsir_book": "tabary",
    "text": "القول في تأويل قوله تعالى\n"
    "حدثنا هناد بن السري قال، حدثنا وكيع، عن سفيان، عن حبيب بن أبي ثابت، عن أبي البختري، عن حذيفة قال\n"
    "حدثني المثنى قال، حدثنا أبو صالح، عن معاوية بن صالح، عن علي بن أبي طلحة، عن ابن عباس قال",
}
RECORDS = {r["ids"]: r for r in (UMAR, UMAR_AGAIN, NOT_UMAR, TABARI)}


@pytest.fixture(autouse=True)
def our_records(monkeypatch):
    """A few records in place of the live collections."""
    monkeypatch.setattr(
        isnad.retrieval, "by_id", lambda _, ids: RECORDS.get(ids, {"error": "none"})
    )
    monkeypatch.setattr(
        isnad.retrieval,
        "with_words",
        lambda text: [("sunnah", r) for r in (UMAR, UMAR_AGAIN, NOT_UMAR)],
    )


def renderer():
    return CitationRenderer(lookup=lambda _, ids: RECORDS.get(ids))


def drawn(text: str, monkeypatch, **more) -> str:
    """The drawing of a narration that is nowhere else."""
    monkeypatch.setattr(isnad.retrieval, "with_words", lambda text: [])
    source, _ = isnad.draw("1:1:1", "", lambda *_: athar("1:1:1", text, **more))
    return source


def men_of(source: str) -> list[str]:
    """The boxes' first lines, from the top of the tree down."""
    return re.findall(r'^\w+(?:\(\[|\[)"([^"<]+)', source, re.MULTILINE)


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


def test_a_linked_hadith_without_stored_chains_is_read_from_its_text(db):
    ids = db.execute(
        "SELECT ids FROM links WHERE record NOT IN (SELECT id FROM records)"
    ).fetchone()[0]
    assert isnad.draw(ids) is None  # its text is not among our records here
    text = "حدثنا قتيبة بن سعيد، حدثنا مالك، عن نافع، عن ابن عمر قال: كذا"
    source, labels = isnad.draw(ids, "", lambda *_: {"text": text, "book": "muslim"})
    assert labels["read"] == "text"
    assert "قتيبة بن سعيد الثقفي" in source and "النبي" not in source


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


# ------------------------------------------------- isnads read from the narration


def test_an_athar_is_drawn_from_its_own_text():
    source, labels = isnad.draw("6:13039:159")
    own = [a for a in source.splitlines() if "==>" in a]
    assert (
        men_of(source)[:6]
        == [
            "عمر بن عبد العزيز الأموي",
            "يحيى بن سعيد الأنصاري",
            "حماد بن زيد الأزدي",
            "إسحاق بن أبي إسرائيل المروزي",
            "ابن أبي الدنيا القرشي",  # the author: he heard Ishaq, the text begins with Ishaq
            "الصمت وآداب اللسان",
        ]
    )
    assert len(own) == 5 and labels["read"] == "text"


def test_the_same_words_in_another_book_are_another_way_and_other_words_are_not():
    source, labels = isnad.draw("6:13039:159")
    assert (labels["shown"], labels["total"]) == (2, 2)
    assert "الإبانة الكبرى" in source and "الشريعة" not in source
    # He says "نبئت": who told him is a gap, never a man, and never left out.
    assert '(["من لم يسم"]):::gap' in source


def test_a_search_outage_costs_the_other_ways_only(monkeypatch):
    def down(text):
        raise ConnectionError

    monkeypatch.setattr(isnad.retrieval, "with_words", down)
    assert isnad.draw("6:13039:159")[1]["total"] == 1


def test_the_prophet_is_on_top_only_when_the_text_says_so(monkeypatch):
    isnad_of = "حدثنا قتيبة بن سعيد، حدثنا مالك، عن نافع، عن ابن عمر "
    for said in (
        "عن النبي ﷺ قال: كذا",
        "أن رسول الله ﷺ قال: كذا",
        "قال: نهى رسول الله ﷺ عن كذا",
    ):
        assert men_of(drawn(isnad_of + said, monkeypatch))[0] == "النبي ﷺ", said
    for said in ("قال: من سب النبي قتل", "قال: كذا", "أنه كان يصلي على النبي ﷺ"):
        top = men_of(drawn(isnad_of + said, monkeypatch))[0]
        assert top == "عبد الله بن عمر العدوي", said


def test_a_man_we_do_not_know_has_his_name_and_no_grade(monkeypatch):
    text = (
        "حدثنا فلاح بن مرزبان الكذائي، عن فلاح بن سهلان، عن نافع، عن ابن عمر قال: كذا"
    )
    source = drawn(text, monkeypatch)
    assert '["فلاح بن مرزبان الكذائي"]:::unknown' in source
    assert '["فلاح بن سهلان"]:::unknown' in source


def test_a_name_many_men_share_is_nobody_until_his_neighbours_tell(monkeypatch):
    alone = drawn("حدثنا سهلان، حدثنا سفيان قال: كذا", monkeypatch, author="")
    assert '["سفيان"]:::unknown' in alone
    told = drawn("حدثنا الحميدي، حدثنا سفيان، عن الزهري قال: كذا", monkeypatch)
    assert "سفيان بن عيينة" in told


def test_two_unknown_men_of_one_name_are_one_only_under_one_teacher(monkeypatch):
    a = athar(
        "1:1:1", "حدثنا سهلان، عن نافع، عن ابن عمر قال: من فعل هذا الفعل فقد أحسن"
    )
    b = athar("1:1:2", "حدثنا سهلان، عن الزهري، عن أنس قال: من فعل هذا الفعل فقد أحسن")
    c = athar(
        "1:1:3",
        "حدثنا سهلان، عن نافع، عن ابن عمر قال: من فعل هذا الفعل فقد أحسن",
        "كتاب آخر",
        "",
    )
    monkeypatch.setattr(
        isnad.retrieval, "with_words", lambda text: [("sunnah", r) for r in (a, b, c)]
    )
    source, labels = isnad.draw("1:1:1", "", lambda *_: a)
    assert labels["total"] == 3
    assert men_of(source).count("سهلان") == 2


def test_an_isnad_we_could_not_finish_says_the_rest_is_in_the_text(monkeypatch):
    source = drawn(
        "حدثنا قتيبة بن سعيد، حدثنا مالك، عن قثقث عن ابن عمر قال: كذا", monkeypatch
    )
    assert men_of(source)[0] == "بقية السند في النص"
    source = drawn("حدثنا قتيبة بن سعيد، حدثنا مالك، قال: كذا", monkeypatch)
    assert men_of(source)[0] == "مالك بن أنس الأصبحي"


def test_a_record_of_many_narrations_needs_the_words_of_one():
    many = {**TABARI, "text": TABARI["text"].partition("\n")[2]}  # opens with one
    for words in ("", "حدثنا يونس قال أخبرنا ابن وهب"):
        assert isnad.draw("tabary:5:44", words, lambda *_: many) is None
    source, labels = isnad.draw("tabary:5:44", "حدثنا هناد بن السري قال حدثنا وكيع")
    assert men_of(source)[0] == "حذيفة بن اليمان العبسي"
    assert "علي بن أبي طلحة" not in source
    # The author's own words before the isnad do not hide it, and words from its
    # middle do not cut its beginning.
    said = "وقد روي في ذلك ما حدثنا هناد بن السري قال حدثنا وكيع عن سفيان قال"
    for words in ("حدثنا هناد بن السري قال", "حدثنا وكيع عن سفيان"):
        source, _ = isnad.draw("tabary:5:44", words, lambda *_: {"text": said})
        assert "هناد بن السري التميمي" in source, words
    # ... but another narration before it on the line is another narration.
    said = "حدثنا قتيبة بن سعيد حدثنا مالك قال: لا بأس به. حدثنا هناد بن السري قال حدثنا وكيع قال"
    source, _ = isnad.draw(
        "tabary:5:44", "حدثنا هناد بن السري", lambda *_: {"text": said}
    )
    assert "وكيع بن الجراح" in source and "مالك" not in source
    # The words stay on the tag, so that the page can ask for the drawing again.
    tag = '<isnad id="tabary:5:44">حدثنا هناد بن السري قال حدثنا وكيع</isnad>'
    text, _ = renderer().render(tag)
    assert f'of="{labels["of"]}"' in text
    assert renderer().render(text.strip())[0] == text


def test_who_opens_with_he_said_is_the_first_man(monkeypatch):
    source = drawn(
        "٣ - قال حنبل: وسمعت أبا نعيم الفضل بن دكين يقول: كذا", monkeypatch, author=""
    )
    assert "أبو نعيم" in men_of(source)[0] or "الفضل بن دكين" in men_of(source)[0]
    assert "حنبل" in men_of(source)[1]


def test_a_footnote_mark_does_not_cut_a_name(monkeypatch):
    source = drawn("فقد أخبرنا قتيبة بن* سعيد، ثنا مالك قال: كذا", monkeypatch)
    assert "قتيبة بن سعيد الثقفي" in source


def test_a_text_without_an_isnad_has_no_drawing(monkeypatch):
    for text in (
        "باب في الإيمان",
        "قال: وسألته عن الرجل يصلي وحده",
        "",
        "من كذب علي فليتبوأ",
        "سمعت منه حديثا فأعجبني",
        "قال أحمد: لا بأس به",
    ):
        lookup = lambda *_, text=text: athar("1:1:1", text)
        assert isnad.draw("1:1:1", "", lookup) is None, text


def test_the_tool_tells_known_men_from_unknown_and_lists_the_other_ways():
    result = isnad.get_isnad("6:13039:159")
    assert result["chains"][0][-1] == "عمر بن عبد العزيز الأموي"
    assert not result["reaches_the_prophet"] and result["isnad_read_whole"]
    assert all(man["rank"] and man["sayings"] for man in result["narrators"])
    assert [way["ids"] for way in result["other_ways"]] == ["1:8206:595"]
    assert describe_result("get_isnad", result, 5)["summary"] == "2 طريقًا"


def test_the_endpoint_draws_athar_too():
    app = FastAPI()
    app.include_router(isnad_router)
    client = TestClient(app)
    body = client.get("/isnad", params={"ids": "6:13039:159"}).json()
    assert body["source"] == isnad.draw("6:13039:159")[0]
    words = "حدثني المثنى قال حدثنا أبو صالح"
    body = client.get("/isnad", params={"ids": "tabary:5:44", "of": words}).json()
    assert "علي بن أبي طلحة" in body["source"]


def test_requests_at_the_same_time_do_not_mix():
    texts = [r["text"] for r in (UMAR, UMAR_AGAIN, NOT_UMAR)] * 20

    def men(text):
        return isnad._read(isnad.Narration("", text, "", None, False)).men

    alone = [men(text) for text in texts]
    for _ in range(5):
        isnad._men.cache_clear()  # so that they all ask the database
        with ThreadPoolExecutor(16) as pool:
            assert list(pool.map(men, texts)) == alone


def test_a_curated_fc450_chunk_is_read_from_its_own_text(monkeypatch):
    """New corpus chunks have opaque `book_id:fc450:index` ids; isnad resolves the
    collection from SQLite and reads the chain from the chunk text."""
    from types import SimpleNamespace

    payload = {
        **UMAR,
        "chunk_id": "2900:fc450:99999",
        "ids": "2900:fc450:99999",
        "collection": "athar",
        "unit_type": "athar",
        "author": "ابن أبي الدنيا",
    }
    fake = SimpleNamespace(
        by_any_id=lambda ids: payload,
        by_id=lambda collection, ids: payload,
        with_words=lambda text, limit=30: [],
    )
    monkeypatch.setattr(isnad, "retrieval", fake)

    drawing = isnad.draw("2900:fc450:99999")
    assert drawing is not None
    source, labels = drawing
    assert source.startswith("flowchart TD")
    assert labels["read"] == "text"

    result = isnad.get_isnad("2900:fc450:99999")
    assert isinstance(result, dict) and result["ids"] == "2900:fc450:99999"
    assert result["chains"]
