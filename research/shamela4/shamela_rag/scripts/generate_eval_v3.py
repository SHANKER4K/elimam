"""Generate additional draft eval queries from pilot chunks using an LLM (OpenCode Go).

For each selected chunk: ask for one natural Arabic question + a verbatim answer span
from the chunk. Validates that the normalized answer span exists in chunk body/heading.
Output: artifacts/eval_queries_v3_generated.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARTIFACTS, connect, normalize_arabic  # noqa: E402

URL = "https://opencode.ai/inference/go/openai/v1/chat/completions"
MODEL = "deepseek-v4.1-flash"

PICK_COUNTS = {
    706: 8, 683: 7, 1220: 6, 6494: 6, 3264: 5,
    305: 4, 995: 4, 4791: 5, 1680: 4, 2111: 4, 3276: 4,
    37: 6, 36: 5, 1009: 4, 4122: 5, 5841: 4, 3016: 4, 3543: 4, 1: 4,
}


def pick_chunks(conn, book_id: int, n: int) -> list[dict]:
    rows = [dict(r) for r in conn.execute(
        """SELECT c.chunk_id, c.book_id, c.chunk_index, c.embed_text, c.heading, c.heading_path,
                  c.page_start, c.page_end, c.token_count, b.title_ar, b.main_author_name_ar, b.category_name_ar
           FROM chunks c JOIN books b ON b.book_id=c.book_id
           WHERE c.variant='c450v2' AND c.book_id=? AND c.token_count BETWEEN 110 AND 440
                 AND length(c.embed_text) >= 500 AND c.heading IS NOT NULL AND length(c.heading) > 2
                 AND c.embed_text NOT LIKE '(%)%'
           ORDER BY c.chunk_index""",
        (book_id,),
    )]
    # Prefer chunks whose text has meaningful letters and not mostly footnotes/numbers
    def score(r: dict) -> float:
        t = r["embed_text"]
        letters = sum(ch.isalpha() for ch in t) / max(1, len(t))
        return letters
    rows = [r for r in rows if score(r) > 0.55]
    if len(rows) <= n:
        return rows
    step = len(rows) / n
    return [rows[int(i * step)] for i in range(n)]


PROMPT = """أنت تبني مجموعة تقييم لمحرك بحث عربي في كتب إسلامية تراثية.
الكتاب: {title}
المؤلف: {author}
القسم/العنوان: {heading}
النص:
\"\"\"{text}\"\"\"

المطلوب: اكتب سؤالًا عربيًا طبيعيًا واحدًا يمكن الإجابة عليه من هذا النص فقط.
- اجعله كأن مستخدمًا يسأل عن المعلومة، ولا تذكر اسم الكتاب أو المؤلف.
- لا تنسخ العنوان حرفيًا إن أمكن؛ نوّع بين سؤال مباشر، وسؤال إعادة صياغة، وسؤال عن معنى أو حكم أو سبب.
- ثم اختر answer_span: عبارة قصيرة (3 إلى 20 كلمة) موجودة حرفيًا في النص أعلاه وتجيب عن السؤال.
- يجب أن تكون answer_span مأخوذة من النص كما هو (بدون تغيير في الكلمات).

أعد JSON فقط دون أي نص إضافي:
{{"query_ar": "...", "answer_span": "...", "style": "factual|paraphrase|topic"}}"""


def call_llm(key: str, session: str, chunk: dict) -> dict | None:
    text = chunk["embed_text"][:2200]
    prompt = PROMPT.format(title=chunk["title_ar"], author=chunk["main_author_name_ar"],
                           heading=chunk.get("heading") or "", text=text)
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.35,
        "max_tokens": 450,
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "x-opencode-session": session}
    last = None
    for attempt in range(4):
        try:
            r = requests.post(URL, headers=headers, json=payload, timeout=90)
            if r.status_code == 429:
                time.sleep(3 * (attempt + 1))
                continue
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", content, re.S)
            if not m:
                last = "no json"
                continue
            data = json.loads(m.group(0))
            q = str(data.get("query_ar", "")).strip()
            span = str(data.get("answer_span", "")).strip()
            style = str(data.get("style", "")).strip() or "unknown"
            if not (8 <= len(q) <= 180) or not (3 <= len(span) <= 220):
                last = "bad lengths"
                continue
            norm_span = normalize_arabic(span)
            hay = normalize_arabic((chunk.get("heading") or "") + " " + chunk["embed_text"])
            if norm_span and norm_span in hay:
                return {"query_ar": q, "answer_span": span, "style": style, "normalized_span": norm_span}
            last = "span not in text"
        except Exception as e:  # noqa: BLE001
            last = str(e)
            time.sleep(2 * (attempt + 1))
    return {"error": str(last)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(ARTIFACTS / "eval_queries_v3_generated.json"))
    args = ap.parse_args()
    key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not key:
        raise SystemExit("OPENCODE_API_KEY missing")
    conn = connect()
    chunks = []
    for bid, n in PICK_COUNTS.items():
        picked = pick_chunks(conn, bid, n)
        chunks.extend(picked)
        print(f"pick {bid}: {len(picked)} chunks (target {n})", flush=True)
    if args.limit:
        chunks = chunks[:args.limit]
    print(f"generating from {len(chunks)} chunks with {MODEL} ...", flush=True)

    def work(i_chunk):
        i, ch = i_chunk
        session = f"shamela-evalgen-{i % args.workers}-v1"
        return i, ch, call_llm(key, session, ch)

    results = []
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, (i, ch)) for i, ch in enumerate(chunks)]
        for fut in concurrent.futures.as_completed(futs):
            i, ch, res = fut.result()
            if res and "error" not in res:
                results.append({"source_chunk_id": ch["chunk_id"], "source_book_id": ch["book_id"],
                                "expected_book_ids": [ch["book_id"]], "query_ar": res["query_ar"],
                                "answer_span": res["answer_span"], "gold_terms": [res["normalized_span"]],
                                "style": res["style"], "expected_page": ch["page_start"],
                                "heading": ch.get("heading"), "status": "draft_v3_generated"})
                print(f"[{len(results)}] {ch['chunk_id']} {res['style']:<10} {res['query_ar'][:70]}", flush=True)
            else:
                print(f"FAIL {ch['chunk_id']} {res}", flush=True)
    # dedupe queries by normalized text
    seen = set(); dedup = []
    for r in sorted(results, key=lambda x: x["source_chunk_id"]):
        qn = normalize_arabic(r["query_ar"])
        if qn in seen:
            continue
        seen.add(qn)
        r["query_norm"] = qn
        dedup.append(r)
    # assign ids q101.. to avoid collisions with existing q001-q056
    for j, r in enumerate(dedup, 101):
        r["query_id"] = f"q{j:03d}"
    Path(args.out).write_text(json.dumps(dedup, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done: valid={len(dedup)}/{len(chunks)} elapsed={time.time()-t0:.1f}s -> {args.out}", flush=True)
    conn.close()


if __name__ == "__main__":
    main()
