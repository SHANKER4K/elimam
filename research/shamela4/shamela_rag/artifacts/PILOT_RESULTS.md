# Pilot Results — Mizan-Embeddings-0.1B on Kaggle (2× T4)

**Date:** 2026-12-28  
**Scope:** 19 pilot books, 51,461 pages, chunks normalized (tashkeel/tatweel removed) and embedded with `ALJIACHI/Mizan-Embeddings-0.1B` (768-d, fp16).  
**Kaggle session:** used, outputs downloaded, session shut down.

## 1. Embedding run

| Variant | Chunks | Max seq length | Batch | GPU | Throughput | Time | Output |
|---|---:|---:|---:|---|---:|---:|---|
| `c450` (max 450 tokens) | 29,415 | 512 | 64 | 1× T4 | 86.6 chunks/s | 339.7 s | 44 MB parquet, fp16 768-d |
| `c850` (max 850 tokens) | 15,319 | 1024 | 64 | 1× T4 | 44.0 chunks/s | 348.4 s | 23 MB parquet, fp16 768-d |

Both jobs ran concurrently (one per T4) with the single-GPU script (`shard-index 0`, `num-shards 2` was not needed for this pilot size). All vectors are normalized (norms ~1.0), dims=768, and match SQLite chunks one-to-one.

Outputs:
- `artifacts/embeddings/pilot_c450.parquet` + `.manifest.json`
- `artifacts/embeddings/pilot_c850.parquet` + `.manifest.json`

## 2. Retrieval evaluation (12 draft queries, local Qdrant dense + BM25 sparse)

Gold = chunks in the expected book containing the normalized gold term; q010 has 11 valid gold chunks, q008 4–5. **This is a small, uncurated draft set — treat numbers as directional, not final.**

| Variant | Mode | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---:|---:|---:|---:|
| c450 | dense | 0.583 | 0.917 | 0.917 | 0.690 |
| c450 | sparse (BM25 Arabic) | 0.250 | 0.500 | 0.667 | 0.376 |
| c450 | hybrid RRF (dense+sparse) | 0.250 | 0.917 | 0.917 | 0.492 |
| c850 | dense | 0.500 | 0.583 | 0.667 | 0.556 |
| c850 | sparse (BM25 Arabic) | 0.167 | 0.583 | 0.667 | 0.368 |
| c850 | hybrid RRF (dense+sparse) | 0.500 | 0.750 | 0.750 | 0.565 |

### Jev 1.13-free reranking (top 10)

| Base retrieval | Base Hit@1 / Hit@5 / MRR | Jev relevance score | Jev score + 0.5×answers |
|---|---|---|---|
| c450 dense | 0.583 / 0.917 / 0.690 | 0.583 / 0.917 / **0.711** | 0.583 / 0.917 / **0.715** |
| c450 hybrid | 0.250 / 0.917 / 0.492 | 0.583 / 0.917 / **0.708** | 0.583 / 0.917 / **0.708** |
| c850 dense | 0.500 / 0.583 / 0.556 | 0.417 / 0.667 / 0.528 | 0.417 / 0.667 / 0.528 |

- 120 candidate scores per run, 4 workers, ~11.4 s total, no rate-limit errors; `billing_source: free`.
- Jev recovers the top-1 lost by naive RRF on c450 (0.25 → 0.583) and slightly improves dense MRR. On c850 it hurts top-1 (0.50 → 0.417) while improving Hit@5.
- Result files: `artifacts/eval/eval_c450.json`, `eval_c850.json`, `rerank_jev_c450_dense.json`, `rerank_jev_c450_hybrid.json`, `rerank_jev_c850_dense.json`.

### Reading the result

1. **c450 (≈350–500 tokens, 512 max) clearly beats c850 (up to 850 tokens, 1024 max) on the pilot** — dense Hit@5 0.917 vs 0.583, MRR 0.690 vs 0.556. The 1024 cap did not help; default remains 512/c450 unless a larger eval reverses this.
2. **Dense Mizan is the stronger base retriever.** BM25 alone is weak on these short Arabic queries; naive RRF drags c450 top-1 down. Hybrid needs tuning (e.g., dense-first with sparse as secondary/weighted, or rely on Jev rerank after broader recall). Do not ship naive equal RRF as-is.
3. **Jev 1.13-free is useful as a reranker**, especially on fused candidates; it is fast and free, and restores precision after RRF. Even the best config left ~1 of 12 queries without a gold hit by rank 10.
4. **Per-query caveats:** q011 (“الطاغوت”) gold chunk is not retrieved by dense at all (query/gold likely poorly chosen); q001 hadith of intentions retrieves Tirmidhi/other-book parallels first (multi-book ambiguity); q005/q007 missed only in c850; q010 has many gold chunks. The eval set needs expansion and multi-book/acceptable-answer gold labels.

## 3. Jev classification (2 samples/book, 38 calls)

Stable/high-confidence: 683, 706, 1220, 3264 → `hadith_primary`; 36, 37 → `tafsir`; 305, 1680, 2111, 4791 → `athar_primary`; 1009, 3016, 3543, 4122, 5841 → `prose`.

**Needs manual review (low confidence / mixed):**
- 1 (`mixed` 0.62/0.48) — aqeedah refutation prose with quoted narrations.
- 995 (`mixed` 0.27/0.34) — al-Sunnah of al-Khallal; intuitively athar-rich, but the selected samples confused Jev.
- 3276 (`mixed` 0.52/0.45) — Sharh Usul I'tiqad al-Lalaka'i (narrations + commentary); `mixed` is plausible.
- 6494 (`mixed` 0.44 / `hadith_primary` 0.52) — Muwatta samples gave `has_prophetic_hadith=false` on sample 0 (sample selection issue); proposed class stored as `hadith_primary` by max confidence, still unreviewed.

`books.proposed_class` is populated but `final_class` is NULL and `curation_status = needs_review` for all pilot books.

## 4. Current pilot artifacts

- `data/shamela_pilot.sqlite` — registry (8,589 books), pilot data, chunks, classifications, eval queries.
- `artifacts/embed_inputs/pilot_c450.jsonl.gz`, `pilot_c850.jsonl.gz`.
- `artifacts/embeddings/*` — fp16 vectors and manifests.
- `artifacts/eval/*` — per-query retrieval and rerank results.
- `artifacts/eval_queries_draft.json` — 12 draft queries; needs expansion and gold review.
- `artifacts/classify_pilot.log`, `artifacts/chunk_pilot.log`.

## 5. Caveats / next steps

1. **Expand eval to 50–100+ queries**, add multi-book acceptable answers and remove/fix ambiguous gold (q011, q001). Also build a held-out set before final chunk-size/fusion choice.
2. **Chunker v2:** hadith-unit boundaries for books with markers; merge/remove tiny footnote/verse fragments (281 c450 chunks <50 tokens, 22 c850); verify TOC section headings; improve athar/number extraction.
3. **BM25/hybrid tuning:** test weighted RRF or dense-first sparse fallback; BM25 alone is weak; consider Qdrant BM25 text index vs FastEmbed sparse vectors; evaluate with Jev rerank.
4. **Jev classifier refinement:** tighter mutually exclusive criteria, more samples for ambiguous books, add LLM fallback/human review for low confidence; do not rely on `has_athar_reports` on hadith books.
5. **Scale-out after eval:** curate approved author/work list, classify all books, chunk approved books, embed on Kaggle in resumable shards, upsert to production Qdrant.
