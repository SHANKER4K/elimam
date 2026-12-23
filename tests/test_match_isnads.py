"""Hadith -> hadith-kg links. Pure text work, needs neither database nor models."""

import csv
from pathlib import Path

from scripts.match_isnads import BOOKS, match

LINKS = Path(__file__).parent.parent / "retrieval" / "isnad_links.csv"

A = "حدثنا قتيبة بن سعيد عن مالك عن نافع عن ابن عمر أن رسول الله نهى عن بيع الثمار"
B = "حدثنا مسدد عن يحيى عن شعبة عن قتادة عن أنس كان النبي أحسن الناس خلقا وأجودهم"
C = "حدثنا أبو نعيم عن سفيان عن منصور عن إبراهيم عن علقمة سجد النبي بعد السلام مرتين"
D = "حدثنا إسحاق عن جرير عن الأعمش عن أبي صالح عن أبي هريرة الإيمان بضع وسبعون شعبة"


def test_a_repeated_hadith_goes_to_the_copy_beside_its_neighbours():
    # B and C come back later in the book; their numbers would point elsewhere.
    book = [A, B, C, D, *["باب آخر من أبواب الكتاب لا يشبه ما قبله"] * 9, B]

    assert match([A, B, C, D], book) == [0, 1, 2, 3]


def test_spelling_and_isnad_verbs_do_not_matter():
    theirs = "وَحَدَّثَنِي قُتَيْبَةُ ابْنُ سَعِيدٍ ، عَنْ مَالِكٍ ، عَنْ نَافِعٍ ، عَنِ ابْنِ عُمَرَ ، قَالَ : إن رَسُولَ الله نَهَى عَنْ بَيْعِ الثِّمَارِ"

    assert match([A], [B, theirs]) == [1]


def test_doubt_gives_no_link():
    assert match([A], [A, A]) == [None]  # two equal places
    assert match(["بمثله"], ["بمثله", A]) == [None]  # too short to tell
    assert match([A], [B, C, D]) == [None]  # not in the book
    assert match([""], [A]) == [None]


def test_shipped_links():
    rows = list(csv.DictReader(LINKS.open(encoding="utf-8")))
    links = {row["ids"]: row for row in rows}

    assert len(links) == len(rows)  # one record per hadith
    assert {ids.split(":")[0] for ids in links} == set(BOOKS)
    # «ثلاثة لهم أجران»: 97 here, 96 there. Joining by number shows a wrong isnad.
    assert links["bukhari:97.0"]["kg_number"] == "96"
    assert links["bukhari:1.0"]["kg_number"] == "1"
