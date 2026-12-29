# Pilot Results v2 — Chunker v2 + Context Prefix + Expanded Eval (56 queries)

**Date:** 2026-12-28  
**Model:** `ALJIACHI/Mizan-Embeddings-0.1B` (768-d, fp16, normalized)  
**Eval:** 56 draft queries (`artifacts/eval_queries_v2.json`), gold = expected book(s) + normalized term matched in body/heading; metrics are chunk-level. Treat as directional (auto-built draft set).

## 1. Chunking progression

| Variant | Chunks | Avg tokens | Max | Chunks <50 tokens | Notes |
|---|---:|---:|---:|---:|---|
| v1 c450 | 29,415 | 335 | 450 | 281 | TOC sections, naive merge |
| v1 c850 | 15,319 | 632 | 850 | 22 | |
| v2 c450v2 | 25,149 | 387 | 450 | 11 | tiny-chunk cleanup; no heading prefix |
| v2 c850v2 | 13,598 | 706 | 850 | 0 | |

## 2. Embedding runs (Kaggle 2× T4, one GPU per variant)

| Run | Chunks | max_seq | Batch | Chunks/s | Time |
|---|---:|---:|---:|---:|---:|
| c450 / c850 (v1) | 29,415 / 15,319 | 512 / 1024 | 64 | 86.6 / 44.0 | 340 / 348 s |
| c450v2 / c850v2 (no context) | 25,149 / 13,598 | 512 / 1024 | 64 | 77.0 / 37.6 | 327 / 362 s |
| c450v2_ctx / c850v2_ctx | 25,149 / 13,598 | 512 / 1024 | 64 | 72.5 / 35.7 | 347 / 381 s |

All sessions were closed after downloading outputs. Final context embeddings are in `artifacts/embeddings/pilot_c450v2.parquet` and `pilot_c850v2.parquet`; no-context embeddings are kept as `*_nocontext.parquet`.

## 3. Retrieval results (56 queries, local Qdrant)

Gold was validated for both v2 variants (no zero-gold queries). v1 c850 run had q025 without a gold chunk (fixed for v2), so its numbers are slightly understated.

| Chunks / embedding | Mode | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---:|---:|---:|---:|
| v1 c450 | dense | 0.5357 | 0.8750 | 0.9286 | 0.6722 |
| v1 c450 | hybrid RRF | 0.4643 | 0.8393 | 0.9286 | 0.6084 |
| v1 c850 | dense | 0.4821 | 0.7857 | 0.8214 | 0.5963 |
| v2 c450v2 — no context | dense | 0.4286 | 0.6786 | 0.8393 | 0.5634 |
| v2 c450v2 — no context | hybrid | 0.4286 | 0.7679 | 0.8214 | 0.5585 |
| **v2 c450v2 — context** | **dense** | **0.7143** | 0.8214 | 0.8929 | 0.7648 |
| **v2 c450v2 — context** | **hybrid** | 0.6964 | **0.8571** | **0.9286** | **0.7713** |
| v2 c850v2 — context | dense | 0.5714 | 0.7500 | 0.8036 | 0.6546 |
| v2 c850v2 — context | hybrid | 0.5357 | 0.8750 | 0.8929 | 0.6553 |

- c450v2 hybrid context: book_hit@1 0.7143, book_hit@10 **1.000**.
- **Heading context prefix is decisive:** c450v2 dense MRR 0.563 → 0.765, Hit@1 0.429 → 0.714; c850v2 dense MRR 0.475 → 0.655, Hit@1 0.339 → 0.571.
- **Chosen default: c450v2 with context prefix, hybrid RRF** (best MRR 0.771, Hit@10 0.929, book_hit@10 1.0); dense is close and has higher Hit@1 (0.714 vs 0.696). c850v2/1024 still trails c450v2/512 overall.

## 4. Jev 1.13-free reranking on expanded set

560 candidate calls (56 queries × top 10 dense, 4 workers, no errors) on c450v2 context:

| Base | Base Hit@1 / Hit@5 / MRR | Jev relevance | Jev score + 0.5×answers |
|---|---|---|---|
| c450v2 dense | 0.714 / 0.821 / 0.765 | 0.393 / 0.786 / 0.558 | 0.375 / 0.804 / 0.535 |

**Jev 1.13 free degraded reranking on the expanded set** (22 of 50 base top-1 hits were replaced). It mis-ranked many short/book-specific lexical queries despite no API errors. Earlier +0.02 MRR on 12 queries did not generalize. Classification with Jev v2 is good; reranking needs a better prompt/state or a different reranker/LLM. Do not enable Jev free reranking by default.

## 5. Jev classification v2 (body-only samples, explicit mawquf/maqtu' vs marfu' criteria)

Stable across two samples for all 19 pilot books:
- `hadith_primary`: 683, 706, 1220, 3264, 6494
- `athar_primary`: 305, 995, 1680, 2111, 3276, 4791
- `tafsir`: 36, 37
- `prose`: 1, 1009, 3016, 3543, 4122, 5841

Lowest confidence: 3276 (0.66/0.81), 6494 (0.93/0.71); still proposed/unreviewed.

## 6. Decisions / next steps

1. **Use chunker v2 + context-prefixed embeddings + c450 (max 512).**
2. **Hybrid RRF is viable** once dense chunks carry heading context; dense-only remains a close baseline. Keep both configurable.
3. **Drop Jev free as reranker for now**; use it for classification. Evaluate a dedicated Arabic/multilingual reranker or a stronger LLM with full heading/book context.
4. **Eval set:** expand to 100–200 queries and review gold/acceptable answers manually; current set is auto-term-based.
5. **Before scale:** manual curation approvals, hadith/athar unit extraction (number, isnad, matn, page), then chunk/embed all approved books in resumable Kaggle shards.
6. Small c450v2 chunks (<50 tokens: 11) remain mostly footnote/verse fragments; acceptable for now.
