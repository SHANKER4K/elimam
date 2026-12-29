"""Jev 1.13 free book-type classifier v2 (raw System One API).

Uses body-only samples (footnotes/apparatus excluded) and explicit criteria:
  - hadith_primary: most narrated units are marfu' prophetic hadith
  - athar_primary: most narrated units are mawquf/maqtu' reports of Salaf
  - prose: authorial prose even if quoting narrations as evidence
  - etc.
Stores two samples per book in pilot_classification_v2, then sets books.proposed_class
from the highest-confidence sample (v1 table kept for audit).
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PILOT, clean_markup, connect, normalize_arabic  # noqa: E402

URL = "https://opencode.ai/inference/systemone/v1/systemone"
MODEL = "jev-1.13-free"

CRITERIA = {
    "hadith_primary": "Most narrated units are marfu' prophetic hadith whose chain ends at the Prophet Muhammad (isnad + matn), even if the book also has athar, fiqh chapters or balaghat. Examples: Sahih al-Bukhari, Sahih Muslim, Sunan al-Tirmidhi, Muwatta Malik, Bulugh al-Maram.",
    "athar_primary": "Most narrated units are mawquf or maqtu' reports whose chain ends at a Companion, Tabi'i or early Salaf (sayings of Ahmad, Ibn Mas'ud, Hasan al-Basri, etc.), not at the Prophet. Some prophetic hadith may appear, but the book is known as a collection of athar. Examples: al-Sunnah of Abdullah ibn Ahmad, al-Shari'ah of al-Ajurri, Masa'il Ahmad, al-Sunnah of al-Khallal.",
    "tafsir": "Primarily Quranic exegesis organized around Quranic verses or surahs.",
    "prose": "Primarily the author's own continuous prose: creed, fiqh, usul, history, biography, language, adab, or refutation. It may quote verses, hadith or athar as evidence, but it is not a narration collection. Example: Sharh al-Aqida al-Tahawiyya, Zad al-Mustaqni', al-Fawakih al-'Adhab.",
    "mixed": "Substantial parts of more than one kind, with no single kind clearly dominant.",
    "reference": "Index, catalogue, bibliography, dictionary, periodical or similar reference work.",
}
INSTRUCTIONS = (
    "Which kind best describes the book's main body content? Choose athar_primary when the main narrated "
    "content are mawquf/maqtu' reports of Companions/Tabi'in/Salaf even if some prophetic hadith are included; "
    "choose hadith_primary only when the main narrated content are marfu' prophetic hadith."
)
SCHEMA = """
CREATE TABLE IF NOT EXISTS pilot_classification_v2 (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    book_id INTEGER NOT NULL REFERENCES books(book_id),
    sample_index INTEGER NOT NULL,
    page_refs TEXT,
    primary_kind TEXT,
    confidence REAL,
    probabilities TEXT,
    usage_json TEXT,
    model TEXT,
    state_hash TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(book_id, sample_index, model)
);
"""


def build_state(book: dict, pages: list[dict], roots: list[str], sample_idx: int) -> tuple[str, list[int]]:
    n = len(pages)
    if n < 8:
        idxs = list(range(n))
    elif sample_idx == 0:
        idxs = [0, n // 4, n // 2, 3 * n // 4, n - 1]
    else:
        idxs = [n // 10, 3 * n // 10, n // 2, 7 * n // 10, 9 * n // 10]
    idxs = sorted(set(idxs))
    parts = []
    for i in idxs:
        p = pages[i]
        body = normalize_arabic(clean_markup(p.get("body") or ""))
        if len(body) > 900:
            body = body[:900] + " …"
        parts.append(f"[صفحة {p.get('page_num')}]\n{body}")
    state = (
        f"العنوان: {book['title_ar']}\nالمؤلف: {book['main_author_name_ar']}\n"
        f"التصنيف في المكتبة: {book['category_name_ar']}\n"
        f"عناوين بارزة من الفهرس: {' | '.join(roots[:12]) if roots else '(لا يوجد)'}\n\n"
        + "\n\n".join(parts)
    )
    refs = [int(pages[i].get("shamela_page_id") or 0) for i in idxs]
    return state, refs


def ask(key: str, state: str) -> dict:
    payload = {
        "model": MODEL, "state": state,
        "questions": {"primary_kind": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": CRITERIA}},
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    last = None
    for attempt in range(5):
        try:
            r = requests.post(URL, headers=headers, json=payload, timeout=90)
            if r.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(str(last))


def main() -> None:
    key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not key:
        raise SystemExit("OPENCODE_API_KEY missing")
    conn = connect()
    conn.executescript(SCHEMA)
    books = [dict(r) for r in conn.execute("SELECT * FROM books WHERE is_pilot=1 ORDER BY book_id")]
    probs_by_book: dict[int, list[dict]] = defaultdict(list)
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
            state, refs = build_state(book, pages, roots, si)
            d = ask(key, state)
            a = d.get("answers", {}).get("primary_kind", {})
            kind = a.get("choice"); conf = float(a.get("confidence") or 0.0); probs = a.get("probabilities") or {}
            conn.execute(
                """INSERT OR REPLACE INTO pilot_classification_v2(book_id,sample_index,page_refs,primary_kind,confidence,probabilities,usage_json,model,state_hash)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (bid, si, json.dumps(refs), kind, conf, json.dumps(probs, ensure_ascii=False),
                 json.dumps(d.get("usage", {}), ensure_ascii=False), MODEL, str(abs(hash(state)) % 10**16)),
            )
            conn.commit()
            probs_by_book[bid].append({"kind": kind, "conf": conf, "probs": probs})
            print(f"{bid:>5} s{si} {kind:<14} conf={conf:.2f} probs={ {k: round(v,2) for k,v in probs.items()} }", flush=True)
            time.sleep(0.15)

        # aggregate probabilities across samples; tie-break by mean confidence
        avg = defaultdict(float)
        k = len(probs_by_book[bid])
        for item in probs_by_book[bid]:
            for name, p in item["probs"].items():
                avg[name] += p / k
        best = max(avg, key=avg.get)
        conn.execute("UPDATE books SET proposed_class=?, final_class=NULL, curation_status='needs_review' WHERE book_id=?", (best, bid))
        conn.commit()
        print(f"  -> {bid} proposed {best} (avg probs { {a: round(v,2) for a,v in avg.items()} })", flush=True)
    conn.close()


if __name__ == "__main__":
    main()
