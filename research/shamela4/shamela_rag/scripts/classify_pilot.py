"""Classify pilot books with Jev 1.13 free (OpenCode Console System One endpoint).

Uses two samples per book (evenly spaced pages + TOC sample) and stores raw
proposed labels in `pilot_classification`; these are NOT final approvals.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from enum import StrEnum
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, BoolCriteria, UseEnumMemberDocstrings
from pydantic_ai.models.system_one import SystemOneModel
from pydantic_ai.providers.system_one import SystemOneProvider

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PILOT, connect, clean_markup, normalize_arabic  # noqa: E402

MODEL = "jev-1.13-free"
BASE_URL = "https://opencode.ai/inference/systemone"


class PrimaryKind(UseEnumMemberDocstrings, StrEnum):
    hadith_primary = "hadith_primary"
    """Primarily a collection of prophetic hadith narrations (isnad + matn), such as Sahih al-Bukhari or Sunan al-Tirmidhi."""

    athar_primary = "athar_primary"
    """Primarily a collection of reports or sayings of Companions, Tabi'in or early Salaf, such as al-Sunnah of Abdullah ibn Ahmad, al-Shari'ah of al-Ajurri or Masa'il Ahmad."""

    tafsir = "tafsir"
    """Primarily Quranic exegesis (tafsir), organized around Quranic verses or surahs."""

    prose = "prose"
    """Primarily ordinary authorial prose: creed, fiqh, usul, history, biography, language, adab, etc., without a dominant collection of individually narrated units."""

    mixed = "mixed"
    """Substantial parts of more than one of the kinds above, such as a prose commentary built around many narrated hadith or athar units."""

    reference = "reference"
    """Index, catalogue, bibliography, dictionary, periodical or similar reference work."""


class BookSampleClassification(BaseModel):
    """Classify a sample of an Arabic Islamic book for retrieval routing."""

    model_config = ConfigDict(use_attribute_docstrings=True)

    primary_kind: PrimaryKind
    """Which single kind best describes the sample as a whole?"""

    is_narration_collection: Annotated[
        bool,
        BoolCriteria(
            true="The main content consists of many individually narrated units, each with an isnad and/or a distinct narration text, rather than continuous authorial prose.",
            false="The main content is continuous authorial prose, commentary, or reference material rather than a sequence of individually narrated units.",
        ),
    ]
    """Is the main content a collection of individually narrated units?"""

    has_prophetic_hadith: Annotated[
        bool,
        BoolCriteria(
            true="The sample contains at least one narration attributed to the Prophet Muhammad as prophetic hadith (isnad + matn), not merely a passing mention.",
            false="The sample does not contain actual prophetic hadith narrations; it only mentions hadith sciences or quotes without a prophetic narration.",
        ),
    ]
    """Does the sample contain actual prophetic hadith narrations?"""

    has_athar_reports: Annotated[
        bool,
        BoolCriteria(
            true="The sample contains reports or sayings attributed to Companions, Tabi'in or early Salaf as narrated content (not merely narrator names inside a prophetic isnad).",
            false="The sample does not contain reports or sayings of Companions, Tabi'in or early Salaf as narrated content.",
        ),
    ]
    """Does the sample contain athar reports of Companions, Tabi'in or early Salaf?"""

    is_commentary: Annotated[
        bool,
        BoolCriteria(
            true="The sample is mainly an author's explanation, commentary or analysis of a base text, hadith or verse, rather than the primary text alone.",
            false="The sample is mainly a primary text or plain exposition, not predominantly commentary on another text.",
        ),
    ]
    """Is the sample mainly commentary or explanation?"""


def build_state(book: dict, pages: list[dict], toc_roots: list[str], sample_idx: int) -> tuple[str, list[int], str]:
    n = len(pages)
    if n == 0:
        raise ValueError("no pages")
    if n < 8:
        idxs = list(range(n))
    elif sample_idx == 0:
        idxs = [0, n // 5, 2 * n // 5, 3 * n // 5, 4 * n // 5, n - 1]
    else:
        idxs = [n // 10, 3 * n // 10, n // 2, 7 * n // 10, 9 * n // 10]
    idxs = sorted(set(idxs))
    passages = []
    for i in idxs:
        p = pages[i]
        body = clean_markup(p.get("body") or "")
        foot = clean_markup(p.get("footnotes") or "")
        text = normalize_arabic(body + ("\n" + foot if foot else ""))
        if len(text) > 1300:
            text = text[:1300] + " …"
        passages.append(f"[صفحة {p.get('page_num')} / تسلسل {p.get('shamela_page_id')}]\n{text}")
    state = (
        f"العنوان: {book['title_ar']}\n"
        f"المؤلف: {book['main_author_name_ar']}\n"
        f"التصنيف في المكتبة: {book['category_name_ar']}\n"
        f"عدد الصفحات: {book['page_count']}\n"
        f"عناوين بارزة من الفهرس: {' | '.join(toc_roots[:15]) if toc_roots else '(لا يوجد)'}\n\n"
        f"مقاطع من الكتاب:\n" + "\n\n".join(passages)
    )
    page_refs = [int(pages[i].get("shamela_page_id") or 0) for i in idxs]
    h = hashlib.sha256(state.encode("utf-8")).hexdigest()[:16]
    return state, page_refs, h


def main() -> None:
    key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not key:
        raise SystemExit("OPENCODE_API_KEY is not set")
    model = SystemOneModel(MODEL, provider=SystemOneProvider(base_url=BASE_URL, api_key=key))
    agent = Agent(model, output_type=BookSampleClassification, instructions="Classify Arabic Islamic book samples for a retrieval system.")

    conn = connect()
    books = [dict(r) for r in conn.execute("SELECT * FROM books WHERE is_pilot=1 ORDER BY book_id")]
    for book in books:
        bid = book["book_id"]
        pages = [json.loads(l) for l in open(PILOT / str(bid) / "pages.jsonl", encoding="utf-8")]
        pages.sort(key=lambda p: p["shamela_page_id"])
        toc = [json.loads(l) for l in open(PILOT / str(bid) / "toc.jsonl", encoding="utf-8")]
        roots = []
        for e in toc:
            if e.get("parent_id") is None:
                t = (e.get("title_text") or "").strip()
                if t and t not in roots:
                    roots.append(t)
        n_samples = 1 if len(pages) < 8 else 2
        for si in range(n_samples):
            state, refs, h = build_state(book, pages, roots, si)
            t0 = time.time()
            last_err = None
            for attempt in range(4):
                try:
                    res = agent.run_sync(state)
                    out: BookSampleClassification = res.output
                    details = res.response.provider_details or {}
                    usage = {}
                    try:
                        usage = res.usage.__dict__ if hasattr(res, "usage") else {}
                    except Exception:
                        usage = {}
                    conn.execute(
                        """INSERT OR REPLACE INTO pilot_classification(book_id,sample_index,page_refs,primary_kind,
                            primary_confidence,primary_probabilities,fields_json,usage_json,model,state_hash)
                           VALUES (?,?,?,?,?,?,?,?,?,?)""",
                        (bid, si, json.dumps(refs), out.primary_kind.value,
                         float((details.get("confidence") or {}).get("primary_kind", 0.0)),
                         json.dumps((details.get("probabilities") or {}).get("primary_kind", {}), ensure_ascii=False),
                         out.model_dump_json(),
                         json.dumps(usage, ensure_ascii=False, default=str), MODEL, h),
                    )
                    conn.commit()
                    print(f"{bid:>5} s{si} {out.primary_kind.value:<14} conf={(details.get('confidence') or {}).get('primary_kind',0):.2f} "
                          f"nar={out.is_narration_collection} hadith={out.has_prophetic_hadith} athar={out.has_athar_reports} comm={out.is_commentary} "
                          f"({time.time()-t0:.2f}s) {book['title_ar'][:40]}", flush=True)
                    last_err = None
                    break
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    print(f"{bid} s{si} attempt {attempt+1} failed: {type(e).__name__}: {e}", flush=True)
                    time.sleep(2 * (attempt + 1))
            if last_err is not None:
                print(f"FAILED {bid} s{si}: {last_err}", flush=True)
            time.sleep(0.2)
    conn.close()


if __name__ == "__main__":
    main()
