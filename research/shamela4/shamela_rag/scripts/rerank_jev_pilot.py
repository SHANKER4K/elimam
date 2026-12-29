"""Rerank c450 dense top-10 candidates with Jev 1.13 free (OpenCode Console endpoint)."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARTIFACTS, connect  # noqa: E402

JEV_URL = "https://opencode.ai/inference/systemone/v1/systemone"
MODEL = "jev-1.13-free"


def score_candidate(key: str, query: str, title: str, heading: str, text: str) -> dict:
    state = (
        f"السؤال: {query}\n"
        f"الكتاب: {title}\n"
        f"العنوان: {heading}\n"
        f"المقطع:\n{text[:2200]}"
    )
    payload = {
        "model": MODEL,
        "state": state,
        "questions": {
            "answers_query": {
                "type": "noul",
                "instructions": "Does this passage directly answer the question asked? Answer yes only if the passage itself contains the answer, not merely related words.",
            },
            "relevance": {
                "type": "score",
                "instructions": "How relevant is this passage for answering the question?",
                "criteria": [
                    "Irrelevant to the question",
                    "Shares topic or words but does not help answer",
                    "Related background but does not answer",
                    "Partially answers the question",
                    "Directly and sufficiently answers the question",
                ],
            },
        },
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    last_err = None
    for attempt in range(5):
        try:
            r = requests.post(JEV_URL, headers=headers, json=payload, timeout=60)
            if r.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            d = r.json()
            ans = d.get("answers", {})
            return {
                "answers_query": float(ans.get("answers_query", {}).get("noul", 0.0)),
                "relevance_score": float(ans.get("relevance", {}).get("score", 0.0)),
                "relevance_confidence": float(ans.get("relevance", {}).get("confidence", 0.0)),
                "relevance_probs": ans.get("relevance", {}).get("probabilities", {}),
                "usage": d.get("usage", {}).get("opencode", {}),
            }
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    return {"error": str(last_err)}


def metrics_for(cids: list[str], gold: set[str]) -> dict:
    return {
        "hit@1": float(bool(cids[:1] and cids[0] in gold)),
        "hit@5": float(any(c in gold for c in cids[:5])),
        "hit@10": float(any(c in gold for c in cids[:10])),
        "mrr": next((1.0 / i for i, c in enumerate(cids[:10], 1) if c in gold), 0.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="c450")
    ap.add_argument("--mode", default="dense")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--queries", default=str(ARTIFACTS / "eval_queries_v2.json"))
    ap.add_argument("--tag", default="v2")
    args = ap.parse_args()
    key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not key:
        raise SystemExit("OPENCODE_API_KEY missing")

    eval_path = ARTIFACTS / "eval" / f"eval_{args.variant}_{args.tag}.json"
    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    queries = {q["query_id"]: q for q in json.loads(Path(args.queries).read_text(encoding="utf-8"))}
    conn = connect()
    tasks = []
    for qid, r in ev["per_query"].items():
        gold = set(r["gold"])
        for cid in r["modes"][args.mode]["top"][:args.top]:
            if cid in gold:
                continue  # keep all candidates; gold labels don't affect scoring
            tasks.append((qid, cid))
        # include gold candidates too (ensures top-k set complete); avoid duplicate
    # Rebuild candidate lists including all top-k (including gold)
    tasks = []
    for qid, r in ev["per_query"].items():
        for cid in r["modes"][args.mode]["top"][:args.top]:
            tasks.append((qid, cid))
    # dedupe
    tasks = list(dict.fromkeys(tasks))
    chunk_rows = {}
    for qid, cid in tasks:
        if cid not in chunk_rows:
            row = conn.execute(
                "SELECT c.chunk_id, c.text, c.heading, b.title_ar FROM chunks c JOIN books b ON b.book_id=c.book_id WHERE c.chunk_id=?",
                (cid,),
            ).fetchone()
            chunk_rows[cid] = dict(row) if row else None
    print(f"scoring {len(tasks)} candidate pairs (variant={args.variant}, mode={args.mode}, top={args.top})", flush=True)

    def work(task):
        qid, cid = task
        row = chunk_rows.get(cid)
        if not row:
            return qid, cid, {"error": "missing chunk"}
        res = score_candidate(key, queries[qid]["query_norm"], row["title_ar"], row["heading"] or "", row["text"])
        return qid, cid, res

    scores = {}
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (qid, cid, res) in enumerate(ex.map(work, tasks), 1):
            scores.setdefault(qid, {})[cid] = res
            if i % 20 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} scored ({time.time()-t0:.1f}s)", flush=True)

    out = {"variant": args.variant, "mode": args.mode, "model": MODEL, "top": args.top, "per_query": {}}
    agg = {name: {"hit@1": 0.0, "hit@5": 0.0, "hit@10": 0.0, "mrr": 0.0} for name in ["dense_base", "jev_score", "jev_score_plus_noul", "jev_noul"]}
    base_agg = ev["summary"][args.mode]
    for qid, r in ev["per_query"].items():
        cids = r["modes"][args.mode]["top"][:args.top]
        gold = set(r["gold"])
        s = scores.get(qid, {})
        def ranking(keyfn):
            return sorted([c for c in cids if "error" not in s.get(c, {"error": "missing"})], key=lambda c: -keyfn(s[c]))
        rankings = {
            "jev_score": ranking(lambda x: x["relevance_score"]),
            "jev_score_plus_noul": ranking(lambda x: x["relevance_score"] + 0.5 * x["answers_query"]),
            "jev_noul": ranking(lambda x: x["answers_query"] + 0.05 * x["relevance_score"]),
        }
        rec = {"gold": sorted(gold), "base_top": cids, "scores": s, "rankings": rankings,
               "metrics": {name: metrics_for(lst, gold) for name, lst in rankings.items()}}
        out["per_query"][qid] = rec
        for name in rankings:
            for k, v in rec["metrics"][name].items():
                agg[name][k] += v
    n = len(ev["per_query"])
    summary = {name: {k: round(v / n, 4) for k, v in d.items()} for name, d in agg.items()}
    summary["dense_base"] = {k: round(base_agg[k], 4) for k in ["hit@1", "hit@5", "hit@10", "mrr"]}
    out["summary"] = summary
    out_path = ARTIFACTS / "eval" / f"rerank_jev_{args.variant}_{args.mode}_{args.tag}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("saved", out_path)


if __name__ == "__main__":
    main()
