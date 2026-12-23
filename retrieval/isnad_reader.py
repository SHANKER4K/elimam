"""Read the isnad a narration opens with: who heard it from whom, as written.

The text is the only source here. Nothing is looked up except which words can be
part of a man's name; who each man is gets decided in `isnad_men.py`.
"""

from __future__ import annotations

import re
from collections.abc import Container
from itertools import product
from typing import NamedTuple

_FOLD = str.maketrans("أإآٱىةؤئ", "اااايهوي")
_MARKS = re.compile(
    r"[\u0610-\u061a\u064b-\u065f\u0670\u0640\u06d6-\u06ed\u200c-\u200f]"
)
# Markup, page numbers, asides, and "رحمه الله" written as one sign.
_DROP = re.compile(
    r"<[^>]*>|<<\d+>>|⦗[^⦘]*⦘|\(¬?[٠-٩\d]+\)|\[[^\]]*\]|[\ufd40-\ufd4f\ufdfa\ufdfb\ufdfd-\ufdff]"
)
_TOKEN = re.compile(
    r"[\u0621-\u065f\u0670\u0671\u0640]+|[^\s\u0621-\u065f\u0670\u0671\u0640]"
)

# "He told us", "I heard", "from": what stands between two men of a chain.
_TOLD = re.compile(
    r"[وف]?(?:(?:حدث|اخبر|انبا|نبا|خبر)(?:ت?نا|ت?ني)(?:ه|ها|هم|هما)?|ق?(?:ا?ث|ا?ن)(?:نا|ني)|ا?نا|انبا|ابنا|دثنا)"
)
_HEARD = re.compile(r"[وف]?(?:سمعت|سمعنا|سمع|سمعه|سمعته|سمعا|سمعوا)")
# What a man did or answered is his athar too, once we know him by name.
_ASKED = frozenset("سالت سالنا سئل رايت وسئل فسئل وسالت".split())
_FROM = frozenset({"عن", "وعن"})
# "that so-and-so told him": the man comes before the verb.
_TOLD_HIM = re.compile(r"(?:حدث|اخبر|انبا|نبا|خبر)ت?(?:ه|هم|هما|ها)|سمع|سمعت")
_SAID = frozenset("قال قالت قالا قالوا يقول تقول يقولان يقولون وقال فقال قالتا".split())
_DOES = _SAID | frozenset("كان كانت سئل كره كتب يكره رخص".split())
_BOTH = frozenset("قالا قالوا كلاهما كلهم جميعا يقولان يقولون".split())
_THAT = frozenset({"ان", "انه", "انها", "انهما", "انهم"})
_MEANING = frozenset({"يعني", "هو", "وهو", "يعنون", "واسمه", "اسمه", "نعني", "يعنيان"})
RELATIVES = frozenset(
    "ابي ابيه ابيها ابوه اباه جده جدي جدها جدته جدتي جدتها عمه عمي عمها عمته عمتي امه امي امها "
    "اخيه اخي اخوه اخته اختها خاله خالي خالته".split()
)
# "It reached me", "I was told": the man who told him is not named.
_UNNAMED = frozenset("عمن بلغني بلغنا بلغه نبيت انبيت اخبرت حدثت".split())
# Words between two links that name nobody.
_ASIDE = frozenset(
    "صلوات رضي الله عنه عنها عنهما عنهم رحمه رحمها ورضي عليه السلام تعالي عز وجل املاء لفظا قراءه "
    "ايضا جميعا كلاهما كلهم يحدث تحدث حفظه مره وحده ابقاه اجازه كتابه مذاكره يذكر واللفظ له".split()
)
_NO_NAME = (
    _SAID
    | _THAT
    | _MEANING
    | _FROM
    | frozenset(
        "ح رضي رحمه رحمها عنه عنها عنهما في علي الي ثم اذا لما لا ما قد كان كانت كنت كنا وكان وكانت لو "
        "يحدث تحدث املاء لفظا قراءه انا اني يذكر ذكر وذكر كلاهما كلهم جميعا وغيره عليه السلام تعالي "
        "يسال سال يقرا فقلت فقيل عمن قلت قلنا سالت سالنا سئل رايت كتب منه منها منهم له لها لهم فيه به مثله نحوه بمثله بنحوه بهذا هذا ذلك وهي هي التي الذي حديث الحديث قوله وعن ايضا".split()
    )
)
_JOINS_NEXT = frozenset(
    "بن ابن ابي ابو ابا بنت ابنه ام مولي عبد زوج ذي ذو صاحب امراه اخي اخو اخت عم عمه خادم وام".split()
)

_SON_OF = frozenset({"بن", "ابن", "بنت", "ابنه", "عبد"})

# What comes before the Prophet ﷺ when the narration is about him.
_OF_PROPHET = frozenset(
    "قال ان كان عن سمعت سمع رايت راي نهي امر امرنا نهانا دخل خرج صلي جاء اتي اتيت بينما بينا قام "
    "لعن سالت سال الي مع عند خطبنا يا علمنا كنا وكان قول رسم فرض قضي بعث".split()
)


class Reading(NamedTuple):
    chains: list[list[str]]  # names as written, from the book's author upwards
    marfu: bool  # the last man takes it from the Prophet ﷺ
    whole: bool  # False when the text goes on naming men we could not read
    matn: str  # folded: what comes after the isnad


class _Token(NamedTuple):
    raw: str
    key: str  # folded; "" for punctuation


def fold(text: str) -> str:
    """Letters only, one spelling: what two editions agree on."""
    return " ".join(
        re.sub(r"[^\u0621-\u064a]+", " ", _MARKS.sub("", text).translate(_FOLD)).split()
    )


# Words that stand for a man the text does not name.
_NOT_NAMED = "من لم يُسمَّ"
_GAP = frozenset({"رجل", "رجلا", "شيخ", "شيخا", "بعض", "امراه", fold(_NOT_NAMED)})


def unnamed(name: str) -> bool:
    """ "رجل من أهل الشام": the text says there was a man, not who."""
    return fold(name) == fold(_NOT_NAMED) or fold(name).split()[0] in _GAP


def name_key(name: str) -> str:
    """A name without its case: أبي/أبا/أبو are one word, and so are ابن and بن."""
    words = fold(name).split()
    out = []
    for i, word in enumerate(words):
        if word in ("ابي", "ابا") and len(words) > 1 and i < len(words) - 1:
            word = "ابو"
        elif word == "ابن":
            word = "بن"
        out.append(word)
    return " ".join(out)


def written(name: str) -> str:
    """A name to show: as the text has it, in the nominative and without tashkeel."""
    first, space, rest = _MARKS.sub("", name).partition(" ")
    return ("أبو" if first in ("أبي", "أبا") and rest else first) + space + rest


def name_in_table(written: str) -> str | None:
    """The key of a name an edition marks in a text; None when it is not only a name."""
    words = name_key(written).split()
    if words and words[0] in ("وبن", "وابن", "وابو", "وابي", "وعبد", "ومحمد"):
        words = name_key(" ".join([words[0][1:], *words[1:]])).split()
    if not 0 < len(words) < 10:
        return None
    if any(_is_told(w) or (w in _NO_NAME and w != "علي") for w in words):
        return None
    return " ".join(words)


def _tokens(text: str) -> list[_Token]:
    out = []
    for raw in _TOKEN.findall(_DROP.sub(" ", text)):
        plain = _MARKS.sub("", raw)
        out.append(
            _Token(
                plain,
                plain.translate(_FOLD) if plain and "ء" <= plain[0] <= "ي" else "",
            )
        )
    return [t for t in out if t.raw]


def _is_told(key: str) -> bool:
    return bool(_TOLD.fullmatch(key) or _HEARD.fullmatch(key))


def links_in(text: str) -> list[int]:
    """Where "حدثنا" and its like stand in the text, first to last."""
    words = re.finditer(r"[\u0621-\u065f\u0670\u0640]+", text)
    return [m.start() for m in words if _is_told(fold(m[0]))]


class _Reader:
    def __init__(self, text: str, words: Container[str], known: Container[str]) -> None:
        self.known = known
        self.tokens = _tokens(text)
        self.words = words

    def key(self, i: int) -> str:
        return self.tokens[i].key if i < len(self.tokens) else ""

    def skip_marks(self, i: int) -> int:
        while i < len(self.tokens) and not self.tokens[i].key:
            i += 1
        return i

    def in_name(self, i: int, first: bool) -> bool:
        key = self.key(i)
        if (
            not key
            or (key not in self.words and (first or not self._must_be_name(i)))
            or _is_told(key)
            or _TOLD_HIM.fullmatch(key)
        ):
            return False
        if key == "علي":  # his name, or the preposition
            return (
                first
                or self.key(i - 1) in _JOINS_NEXT
                or self.key(i + 1) in ("بن", "ابن")
            )
        return key not in _NO_NAME or self.key(i - 1) == "عبد"

    def _must_be_name(self, i: int) -> bool:
        """No man we know has this word, but it is after "بن" or a nisba that ends
        the name."""
        if self.key(i - 1) in _SON_OF:
            return True
        ends = not self.key(i + 1) or self._is_new_link(i + 1)
        return ends and bool(re.fullmatch(r"ال\w+ي", self.key(i)))

    def prophet(self, i: int) -> bool:
        key = self.key(i)
        if key in ("النبي", "للنبي"):
            return True
        return key in ("رسول", "نبي", "لرسول") and self.key(i + 1) == "الله"

    def names(self, i: int) -> tuple[list[str], int]:
        """The man, or the men joined by و, that start at token i."""
        found: list[list[str]] = []
        current: list[str] = []
        i = self.skip_marks(i)
        while self.key(i) in ("لي", "لنا", "الي", "الشيخ", "الامام", "ايضا"):
            i += 1
        while i < len(self.tokens):
            key = self.key(i)
            before = fold(current[-1]) if current else ""
            if not key:  # a mark ends the name, unless "، وفلان" goes on
                j = self.skip_marks(i)
                if before in _SON_OF:  # a footnote mark: "صالح بن* سهيل"
                    i = j
                    continue
                if current and self._joined(j):
                    i = j
                    continue
                break
            if self.prophet(i):
                if current and before == "اصحاب":
                    current.append("النبي")
                    i += 1 if key == "النبي" else 2
                    break
                if current and before in (
                    "زوج",
                    "مولي",
                    "صاحب",
                    "خادم",
                    "عم",
                    "ابنه",
                    "بنت",
                    "زوجه",
                    "ازواج",
                ):
                    current.pop()
                    i += 1 if key == "النبي" else 2
                    continue
                break
            if current and before not in _JOINS_NEXT and self._joined(i):
                found.append(current)
                current = [self.tokens[i].raw[1:]]
                i += 1
                continue
            if not self.in_name(i, not current):
                break
            current.append(self.tokens[i].raw)
            i += 1
        if current:
            found.append(current)
        men = [" ".join(words) for words in found]
        # One word nobody is known by is a word of the story, not a man.
        told = not self.key(i) or self._is_new_link(i) or self.key(i) in _SAID
        return [
            m
            for m in men
            if " " in m or told or name_key(m) in self.known or fold(m) in _GAP
        ], i

    def _joined(self, i: int) -> bool:
        key = self.key(i)
        rest = key[1:]
        return (
            key.startswith("و")
            and len(rest) > 1
            and rest in self.words
            and rest not in _NO_NAME
            and not _is_told(key)
            and not _is_told(rest)
            and not (
                key in self.words
                and rest not in ("ابن", "ابو", "ابي", "عبد", "ابا")
                and len(rest) < 3
            )
        )

    def is_man(self, names: list[str]) -> bool:
        return len(names) == 1 and name_key(names[0]) in self.known

    def after_aside(self, i: int, any_word: bool = False) -> int | None:
        """The next link, when it is near: past "من كتابه مرتين", "وكان ثقة"."""
        any_word = any_word or bool(re.match(r"من|في|سنه|ب[^ن]|و", self.key(i)))
        for j in range(i, min(i + 9, len(self.tokens))):
            if self.tokens[j].raw in '"«.' or (
                self.tokens[j].raw == ":" and self.key(j - 1) not in _SAID
            ):
                return None
            if not (self.key(j) in _FROM or _TOLD.fullmatch(self.key(j))):
                continue
            if (any_word or self._said_before(j)) and self.names(j + 1)[0]:
                return j
        return None

    def _said_before(self, i: int) -> bool:
        i -= 1
        while i > 0 and not self.tokens[i].key:
            i -= 1
        return self.key(i) in _SAID

    def read(self) -> Reading:
        chain: list[list[str]] = []
        branches: list[list[list[str]]] = []
        both = None  # where the branches meet, when the text says "قالا"
        marfu = answered = False
        said = True  # was the last word "he said", so that "وحدثنا" goes on
        i = 0
        while i < len(self.tokens):
            key = self.key(i)
            if not key:
                i += 1
                continue
            if key == "ح" and chain:
                branches.append(chain)
                chain, both, said = [], None, True
                i += 1
                continue
            if self.prophet(i):
                marfu = bool(chain)
                break
            if (
                key == "ابنا" and chain and len(chain[-1]) > 1
            ):  # "أبو بكر وعثمان ابنا أبي شيبة"
                names, end = self.names(i + 1)
                chain[-1] = (
                    [f"{man} بن {names[0]}" for man in chain[-1]]
                    if names
                    else chain[-1]
                )
                i = end
                continue
            read_to = key in ("قري", "قرات", "وقرات") and self.key(i + 1) == "علي"
            if read_to:
                i += 1
            if read_to or key in _FROM or _is_told(key):
                if self.prophet(self.skip_marks(i + 1)):
                    marfu = bool(chain)
                    break
                if key in ("عن", "سمعت", "سمع") and not chain and i > 6:
                    break
                names, end = self.names(i + 1)
                if not names:
                    if self._is_new_link(end):  # "حدثنا قال حدثنا", "عن سمعت"
                        i = end
                        continue
                    break
                if key.startswith("و") and chain and not said and _TOLD.fullmatch(key):
                    branches.append(chain)
                    chain, both = [], None
                chain.append(names)
                said = False
                i = end
                continue
            if key in _MEANING and chain:
                names, end = self.names(i + 1)
                if not names:
                    near = self.after_aside(i, any_word=True)
                    if near is None:
                        break
                    i = near
                    continue
                last = chain[-1][-1]
                more = names[0]
                chain[-1][-1] = (
                    f"{last} {more}"
                    if fold(more).startswith(("بن ", "ابن "))
                    else (more if len(more.split()) > 1 else last)
                )
                i = end
                continue
            if key == "ان" and chain:  # "أن فلانا حدثه"
                names, end = self.names(i + 1)
                j = self.skip_marks(end)
                while self.key(j) in _ASIDE:
                    j = self.skip_marks(j + 1)
                if self.is_man(names) and self.key(j) in _DOES:
                    chain.append(names)
                    i, said = j, True
                    continue
                if names and _TOLD_HIM.fullmatch(self.key(j)):
                    chain.append(names)
                    i = j + (0 if self.key(j).startswith("سمع") else 1)
                    said = True
                    continue
                if self.prophet(self.skip_marks(i + 1)):
                    marfu = True
                break
            if key in _SAID or key in ("كان", "ان"):
                if key in _BOTH and branches and both is None:
                    both = len(chain)
                names, end = self.names(i + 1)
                j = self.skip_marks(end)
                if not chain and not (_is_told(self.key(j)) or self.key(j) in _SAID):
                    names = []  # "قال أحمد: كذا" opens an opinion, not an isnad
                if self.prophet(self.skip_marks(i + 1)) and chain:
                    marfu = True
                    break
                goes_on = (
                    self.key(j) in _SAID
                    or _is_told(self.key(j))
                    or self.key(j) in _FROM
                )
                colon = (
                    end < len(self.tokens)
                    and self.tokens[end].raw == ":"
                    and key != "كان"
                )
                if self.is_man(names) and (goes_on or colon):
                    chain.append(names)
                    said = False
                    i = end
                    if self.key(j) in _SAID:  # "قال مجاهد: قال ..." may go on
                        i = j
                    continue
                if key == "كان":
                    break
                said = True
                i += 1
                continue
            if key in _BOTH and branches and both is None:
                both = len(chain)
            if (
                key in _ASIDE
                or key in _THAT
                or (not chain and key in ("فقد", "وقد", "قد"))
                or (_TOLD_HIM.fullmatch(key) and self.key(i + 1) in _FROM)
            ):
                i += 1
                continue
            if key in _UNNAMED and chain:  # "from one who told him"
                chain.append([_NOT_NAMED])
                i += 1 + (key == "عمن" and self.key(i + 1) not in _FROM)
                said = False
                continue
            if key == "كتب" and chain and self.key(i + 1) != "الي":
                names, end = self.names(i + 1 + (self.key(i + 1) == "الينا"))
                if self.is_man(names):
                    chain.append(names)
                    i, answered = end, True
                break
            if key in _ASKED and chain:
                names, end = self.names(i + 1)
                if self.is_man(names):
                    chain.append(names)
                    i, answered = end, True
                break
            # After a comma an aside may open with any word; after "قال:" that is what
            # he said, and the next isnad on the line is another narration's.
            aside = not self.key(i - 1) and self.tokens[i - 1].raw != ":"
            near = self.after_aside(i, any_word=aside) if chain else None
            if near is None:
                break
            i = near
        marfu = marfu or self._marfu_ahead(i)
        whole = marfu or answered or not self._more_links(i)
        matn = " ".join(token.key for token in self.tokens[i:] if token.key)
        return Reading(_paths(branches, chain, both), marfu, whole, matn)

    def _more_links(self, i: int) -> bool:
        """A link the reader stopped before: "قال: حدثنا", "، عن" within a few words."""
        for j in range(i, min(i + 10, len(self.tokens) - 1)):
            if _TOLD.fullmatch(self.key(j)) and self.key(j) not in (
                "انا",
                "نا",
                "وانا",
            ):
                return True
            if self.key(j) in _FROM and (j == i or not self.key(j - 1)):
                return True
        return False

    def _is_new_link(self, i: int) -> bool:
        i = self.skip_marks(i)
        return i < len(self.tokens) and (self.key(i) in _FROM or _is_told(self.key(i)))

    def _marfu_ahead(self, i: int) -> bool:
        """His words or deeds follow: "كان النبي", "نهى رسول الله", but not "من سب النبي"."""
        words = [j for j in range(i, min(i + 14, len(self.tokens))) if self.key(j)][:6]
        for n, j in enumerate(words):
            if self.prophet(j):
                return n > 0 and self.key(words[n - 1]) in _OF_PROPHET
        return False


def _paths(branches, chain, both) -> list[list[str]]:
    """One list per way through the text: joint men and "ح" each open a way."""
    whole = [chain] if chain else []
    for branch in branches:
        last = {name_key(name) for name in branch[-1]}
        meet = next(
            (n for n, men in enumerate(chain) if last & {name_key(m) for m in men}),
            None,
        )
        if meet is not None:
            whole.append(branch[:-1] + chain[meet:])
        elif both is not None and both < len(chain):
            whole.append(branch + chain[both:])
        elif not chain:
            whole.append(branch)
    out: list[list[str]] = []
    for way in whole:
        for path in product(*way):
            if list(path) not in out:
                out.append(list(path))
            if len(out) == 24:
                return out
    return out


def read(text: str, words: Container[str], known: Container[str]) -> Reading:
    return _Reader(text, words, known).read()
