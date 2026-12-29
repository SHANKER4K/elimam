"""Citation tag refill: pure string/rapidfuzz work with a fake lookup."""

from retrieval.citations import CitationRenderer, CitationStream, plain_text

VERSE = (
    "اللَّهُ لَا إِلَٰهَ إِلَّا هُوَ الْحَيُّ الْقَيُّومُ ۚ "
    "لَا تَأْخُذُهُ سِنَةٌ وَلَا نَوْمٌ"
)

PAYLOADS = {
    ("quran", "2:255"): {
        "ids": "2:255",
        "text": VERSE,
        "surah": "البقرة",
        "surah_number": 2,
        "ayah_number": 255,
    },
    ("hadith", "20:fc450:00000"): {
        "ids": "20:fc450:00000",
        "text": "إِنَّمَا الأَعْمَالُ بِالنِّيَّاتِ، وَإِنَّمَا لِكُلِّ امْرِئٍ مَا نَوَى",
        "book_name": "صحيح البخاري",
        "author": "البخاري",
        "category_name": "كتب السنة",
        "unit_type": "hadith",
        "page_start": 1,
        "page_end": 1,
    },
    ("tafsir", "5606:fc450:00003"): {
        "ids": "5606:fc450:00003",
        "text": "قوله تعالى: أفلا يتدبرون القرآن.\nقال المفسرون: ...",
        "book_name": "أضواء البيان",
        "author": "الشنقيطي",
        "unit_type": "section",
    },
    ("athar", "2900:fc450:00124"): {
        "ids": "2900:fc450:00124",
        "text": "١٢٥ - حَدَّثَنِي مُحَمَّدُ بْنُ الْحُسَيْنِ ... قَالَ إِبْرَاهِيمُ بْنُ أَدْهَمَ",
        "book_name": "الزهد لابن أبي الدنيا",
        "author": "ابن أبي الدنيا",
        "unit_type": "athar",
    },
    ("hadith_studies", "5821:fc450:00047"): {
        "ids": "5821:fc450:00047",
        "text": "مفردات الحديث: إنما أداة حصر...",
        "book_name": "شرح التجريد الصريح",
        "author": "الخضير",
        "unit_type": "section",
    },
    ("books", "16:fc450:00000"): {
        "ids": "16:fc450:00000",
        "text": "حكم التقليد\n- جواب عن سؤال في حكم التقليد للعامي.\n- حكم تقليد المذاهب الأربعة.",
        "book_name": "حكم التقليد",
        "author": "حمد بن ناصر آل معمر",
        "category_name": "الفقه",
        "unit_type": "section",
        "page_start": 6,
        "page_end": 6,
    },
}


def lookup(collection: str, ids: str):
    return PAYLOADS.get((collection, ids), [])


def renderer() -> CitationRenderer:
    return CitationRenderer(lookup=lookup)


def test_exact_anchor_returns_the_source_text_with_its_diacritics():
    text, cards = renderer().render('<quran id="2:255">لا تأخذه سنة</quran>')

    assert cards[0]["match"] == "exact"
    assert cards[0]["text"] == "لَا تَأْخُذُهُ سِنَة"
    assert cards[0]["surah"] == "البقرة"
    assert cards[0]["ayah_number"] == 255
    assert "لَا تَأْخُذُهُ سِنَة" in text
    assert 'surah="البقرة"' in text


def test_typo_anchor_still_lands_on_the_right_span():
    _, cards = renderer().render('<quran id="2:255">لا تأخذه سنه ولا نوم</quran>')
    assert cards[0]["match"] == "fuzzy"
    assert cards[0]["text"] == "لَا تَأْخُذُهُ سِنَةٌ وَلَا نَوْم"


def test_absent_anchor_falls_back_to_the_whole_chunk():
    _, cards = renderer().render('<quran id="2:255">ليس في الآية</quran>')
    assert cards[0]["match"] == "fallback"
    assert cards[0]["text"] == VERSE


def test_unknown_id_drops_the_tag_and_keeps_the_words():
    text, cards = renderer().render('<quran id="9:9">كلام بلا مصدر</quran>')
    assert cards == [] and text == "كلام بلا مصدر" and "<" not in text


def test_hadith_card_shows_the_whole_record_and_labels():
    rendered, cards = renderer().render(
        '<hadith id="20:fc450:00000">إنما الأعمال بالنيات</hadith>'
    )
    card = cards[0]
    assert card["collection"] == "hadith"
    assert card["text"] == PAYLOADS[("hadith", "20:fc450:00000")]["text"]
    assert card["book_name"] == "صحيح البخاري"
    assert card["author"] == "البخاري"
    assert card["unit_type"] == "hadith"
    assert 'id="20:fc450:00000"' in rendered
    assert 'page_start="1"' in rendered


def test_tafsir_athar_and_study_use_whole_record_and_tag_aliases():
    _, tafsir = renderer().render('<tafsir id="5606:fc450:00003">أفلا يتدبرون</tafsir>')
    assert "قال المفسرون" in tafsir[0]["text"]
    assert tafsir[0]["collection"] == "tafsir"

    _, athar = renderer().render('<athar id="2900:fc450:00124">إبراهيم</athar>')
    assert "إِبْرَاهِيمُ بْنُ أَدْهَمَ" in athar[0]["text"]
    assert athar[0]["collection"] == "athar"

    rendered, study = renderer().render('<study id="5821:fc450:00047">مفردات الحديث</study>')
    assert study[0]["collection"] == "hadith_studies"
    assert "أداة حصر" in study[0]["text"]
    assert rendered.startswith("<study ")


def test_book_card_keeps_the_cited_span_not_the_whole_chunk():
    _, cards = renderer().render(
        '<book id="16:fc450:00000">حكم تقليد المذاهب الأربعة</book>'
    )
    assert cards[0]["collection"] == "books"
    assert cards[0]["book_name"] == "حكم التقليد"
    assert cards[0]["text"] == "حكم تقليد المذاهب الأربعة"
    assert cards[0]["match"] == "exact"


def test_a_full_quote_resolves_to_the_whole_span_inside_one_tag():
    quote = "الله لا إله إلا هو الحي القيوم ۚ لا تأخذه سنة ولا نوم"
    text, cards = renderer().render(f'<quran id="2:255">{quote}</quran>')

    assert cards[0]["match"] == "exact"
    # the span runs through the last base letter (its trailing haraka is outside)
    matched = VERSE[:-1]
    assert cards[0]["text"] == matched
    # the whole quote is the tag body; no quote text leaks outside the tag
    assert text.startswith('<quran id="2:255" match="exact"')
    assert text.endswith(f">{matched}</quran>")
    assert text.count("<quran") == 1


def test_stream_reassembles_a_tag_split_across_deltas():
    stream = CitationStream(renderer())
    pieces = ['الجواب: <qur', 'an id="2:255">لا تأ', "خذه سنة</qur", "an> والله أعلم."]

    text, cards = "", []
    for piece in pieces[:3]:
        chunk, new_cards = stream.feed(piece)
        assert "<" not in chunk, chunk
        text += chunk
        cards += new_cards

    chunk, new_cards = stream.feed(pieces[3])
    text += chunk
    cards += new_cards

    assert text.startswith("الجواب: ") and text.endswith(" والله أعلم.")
    assert "لَا تَأْخُذُهُ سِنَة" in text
    assert len(cards) == 1


def test_stream_holds_text_until_the_tag_closes():
    stream = CitationStream(renderer())
    first, cards = stream.feed('<quran id="2:255">لا تأخذه سنة')
    assert first == "" and cards == []
    tail = stream.flush()
    assert tail.startswith("<quran id=")


def test_plain_projection_has_no_markup():
    text, _ = renderer().render('<quran id="2:255">لا تأخذه سنة</quran>')
    plain = plain_text(text)
    assert "<" not in plain and ">" not in plain
    assert "«لَا تَأْخُذُهُ سِنَة»" in plain
    assert "[البقرة: 255]" in plain


def test_rendering_is_idempotent():
    once, _ = renderer().render('<quran id="2:255">لا تأخذه سنة</quran>')
    twice, cards = renderer().render(once)
    assert twice == once and len(cards) == 1


def test_text_outside_tags_is_untouched():
    original = "قال تعالى كذا وكذا. ثم قال: نهاية."
    text, cards = renderer().render(original)
    assert text == original and cards == []


def test_a_search_outage_keeps_the_words():
    def down(collection, ids):
        raise ConnectionError("qdrant unreachable")

    text, cards = CitationRenderer(lookup=down).render(
        'قال <hadith id="20:fc450:00000">إنما الأعمال</hadith>.'
    )
    assert text == "قال إنما الأعمال." and cards == []


def test_same_record_twice_in_a_message_shows_one_card():
    text, cards = renderer().render(
        '<athar id="2900:fc450:00124">إبراهيم</athar> ثم '
        '<athar id="2900:fc450:00124">أدهم</athar>'
    )
    assert len(cards) == 1 and text.count("<athar ") == 1


def test_page_markers_and_blank_lines_never_reach_a_card():
    payload = {
        "ids": "1:fc450:0",
        "text": "سطر أول\r\r⦗٢٤٤⦘\r\rسطر ثان <<51>>",
        "book_name": "كتاب",
    }
    r = CitationRenderer(lookup=lambda c, i: payload)
    text, cards = r.render('<athar id="1:fc450:0">سطر ثان</athar>')
    assert cards[0]["text"] == "سطر أول سطر ثان"
    assert "<<" not in cards[0]["text"] and "⦗" not in cards[0]["text"]
    assert "\n\n" not in text
