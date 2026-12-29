# Pilot Results v3 — Expanded Eval (144 queries)

**Date:** 2026-12-28  
**Embeddings:** Mizan-Embeddings-0.1B, 768-d fp16, context-prefixed (`embedding_text = book/heading context + normalized body`).  
**Eval:** `artifacts/eval_queries_v3.json` — 144 queries = 56 authored + 88 generated from pilot chunks by `deepseek-v4.1-flash` and auto-validated (answer span must exist verbatim in chunk body/heading). All 144 have ≥1 gold chunk in both c450v2 and c850v2. No zero-gold queries.

## Main results (144 queries, local Qdrant)

| Variant | Mode | Hit@1 | Hit@5 | Hit@10 | MRR@10 | Book Hit@10 |
|---|---|---:|---:|---:|---:|---:|
| **c450v2 (512)** | **hybrid RRF** | **0.5486** | **0.7778** | **0.8750** | **0.6517** | **0.9583** |
| c450v2 (512) | dense | 0.4583 | 0.6111 | 0.7014 | 0.5257 | 0.7917 |
| c450v2 (512) | sparse BM25 | 0.3889 | 0.6389 | 0.7569 | 0.4960 | 0.8681 |
| c850v2 (1024) | hybrid RRF | 0.4444 | 0.7153 | 0.7778 | 0.5510 | 0.8958 |
| c850v2 (1024) | dense | 0.3194 | 0.5069 | 0.5764 | 0.4025 | 0.7639 |
| c850v2 (1024) | sparse BM25 | 0.3125 | 0.6181 | 0.6944 | 0.4361 | 0.8542 |

**Conclusion:** c450v2 (max 512) with **hybrid RRF** is the best configuration on the 144-query set (beats dense and sparse, and beats c850v2 clearly). c450v2/512 remains the default.

## Split by query source (c450v2)

| Subset | Mode | Hit@1 | Hit@5 | Hit@10 | MRR |
|---|---|---:|---:|---:|---:|
| Authored 56 | dense | 0.7143 | 0.8214 | 0.8929 | 0.7648 |
| Authored 56 | hybrid | 0.6964 | 0.8571 | 0.9286 | 0.7713 |
| Generated 88 | dense | 0.2955 | 0.4773 | 0.5795 | 0.3735 |
| Generated 88 | sparse | 0.4091 | 0.7045 | 0.7955 | 0.5323 |
| Generated 88 | hybrid | 0.4545 | 0.7273 | 0.8409 | 0.5755 |

The generated queries are harder and lean more lexical (they were written from chunk wording), so BM25/hybrid help there; natural authored queries favor dense slightly. Hybrid is the robust default across both.

## Other findings (carried forward)

- **Context prefix is essential:** moving from no-context v2 chunks to context-prefixed v2 raised c450v2 dense MRR 0.563 → 0.765 and Hit@1 0.429 → 0.714 on the 56-query subset.
- **c850/1024 did not outperform c450/512** on any expanded evaluation.
- **Jev 1.13-free reranking:** disabled by default — on 56 queries it dropped c450v2 dense Hit@1 from 0.714 to 0.393. Keep Jev for classification only until a better reranker/prompt is tested.
- **Jev classification v2:** all 19 pilot books stable from body-only samples (`hadith_primary`: 683, 706, 1220, 3264, 6494; `athar_primary`: 305, 995, 1680, 2111, 3276, 4791; `tafsir`: 36, 37; `prose`: 1, 1009, 3016, 3543, 4122, 5841). Still proposed/unreviewed.
- **Curation:** `artifacts/pilot_curation_sheet.csv` prepared for human approval (all 19 remain `needs_review`; no auto-approval).

## Caveats

- 88 generated queries are draft/auto-validated; some ask about editorial introductions/footnotes (e.g., edition notes, publisher prizes) rather than core religious content. Manual gold review/removal is recommended.
- Gold = term/heading match within expected book; not yet multi-book acceptable-answer labeling.
- Eval set and Qdrant run are local; reranking and larger-scale QA remain future work.

## Files

- `artifacts/eval_queries_v3.json` — 144 queries
- `artifacts/eval_queries_v3_generated.json` — 88 generated rows (with source_chunk_id, answer_span)
- `artifacts/eval/summary_v3.json`, `summary_all_v3.json`
- `artifacts/eval/eval_c450v2_v3.json`, `eval_c850v2_v3.json`
- `artifacts/pilot_curation_sheet.csv`
- `artifacts/embeddings/pilot_c450v2.parquet`, `pilot_c850v2.parquet`
- `data/shamela_pilot.sqlite`
