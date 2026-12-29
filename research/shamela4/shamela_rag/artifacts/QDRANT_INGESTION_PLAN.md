# Qdrant Ingestion Plan — Approved Shamela Corpus (`fc450`)

Status: **completed on the full corpus (2026-12-29)** and migrated into this project.
- Embeddings: 8 Parquet shards in `artifacts/embeddings_fc450/` (1,559,305 × 768 fp16).
- Lean chunks DB: `data/fc450_chunks.sqlite` (1,559,305 chunks, max 490 embedding tokens).
- Qdrant: **local** Qdrant 1.21.0 via the root `docker-compose.yaml` service `qdrant` at
  `http://127.0.0.1:6333` (compose network `http://qdrant:6333`), storage `data/qdrant_storage/`;
  all 5 Shamela collections `green` (1,559,305 points) plus `approved_quran_v1` (6,236 verses),
  aliases `approved_<collection>_v1`. Elimam's `retrieval/` now queries these aliases directly
  (Mizan + Arabic BM25 + RRF, SQLite text join; no reranker).
- Full ingestion: 4,532.8s (~75.5 min), 344 pts/s, `empty_sparse=23`; dense originals are
  stored as `datatype=float16` + Binary Quantization (rescore default on) to fit local disk.
- The `/tmp/opencode/qdrant-env` path below was the temporary ingestion environment; on a
  fresh machine install `requirements-shamela.txt` into a venv and use that Python instead.

```bash
PY=python   # venv with: pip install -r requirements-shamela.txt
```

## 1. Corpus and collections

Approved corpus (`approved_books`): 2,438 books, 1,905,832 pages, 198 authors (phase 1.3),
chunked as variant `fc450` (~1.5–2M chunks expected). Five Shamela collections:

| Collection | Books | Pages | Content |
|---|---:|---:|---|
| `hadith` | 395 | 447,866 | Hadith texts (isnad + matn), numbered units |
| `athar` | 92 | 149,085 | Sayings of Companions / Successors / Salaf |
| `tafsir` | 91 | 131,600 | Quran exegesis |
| `hadith_studies` | 221 | 226,433 | Hadith commentaries, sciences, takhrij, ilal |
| `books` | 1,639 | 950,848 | Aqeedah, fiqh, usul, language, history, biographies, adab, etc. |

- Collection membership and all book/author metadata come from `approved_books` in
  `data/shamela_pilot.sqlite` (read-only) joined with `author_allowlist` (death `99999` / negative -> `null`).
- Chunk text and chunk-level metadata come from the lean chunks DB `data/fc450_chunks.sqlite`
  (read-only). Vector order comes from the embedding shards, never assumed to match SQLite order.
- **No text is stored in Qdrant.** `text` / `embed_text` / `embedding_text` stay in SQLite
  (`data/shamela_pilot.sqlite` + `data/fc450_chunks.sqlite`); Qdrant returns `chunk_id`, and the API
  layer joins back to SQLite for snippets.
- `quran` is **not** a Shamela collection (see §11).

## 2. Naming and aliases (blue/green)

| Purpose | Name |
|---|---|
| Physical collection | `approved_<collection>_<version>_<generation>` e.g. `approved_hadith_v1_blue` |
| Public alias (used by apps) | `approved_<collection>_<version>` e.g. `approved_hadith_v1` |
| Defaults | `version=v1`, `generation=blue` |

Blue/green strategy:
1. Initial load: `--generation blue --create --upsert` creates the physical collections,
   payload indexes and (because the aliases do not exist yet) points `approved_*_v1` at blue.
2. Rebuild / model or chunker change: ingest into `--generation green --create --upsert`
   (aliases untouched while green is filling; deterministic UUIDs make resume safe). Validate green
   against the eval queries and counts, then re-run with `--activate-alias` (or run a tiny
   `--generation green --activate-alias` no-op) to atomically delete + recreate each alias onto green.
3. Rollback is the same operation with `--generation blue --activate-alias`; blue is kept until the
   next rebuild.
4. `--collections hadith,books --generation green --activate-alias` switches only those aliases.

Qdrant `update_collection_aliases` executes the alias swap as one request
(`DeleteAliasOperation` then `CreateAliasOperation`). Apps should query the alias, never the physical name.

## 3. Collection configuration

Every collection uses the same named-vector layout:

| Setting | Value |
|---|---|
| Dense vector `dense` | size **768**, distance **Cosine**, `on_disk=True`, `datatype=float16` (1,536 B/vector on disk for rescoring) |
| Sparse vector `bm25` | `SparseVectorParams(modifier=Modifier.IDF, index=SparseIndexParams(on_disk=True))` |
| Quantization | `BinaryQuantization(binary=BinaryQuantizationConfig(always_ram=True))` — 1-bit, quantized vectors in RAM |
| Rescoring | On (Qdrant default for binary quantization); query-time `rescore=True` + `oversampling=3.0` (§7) |
| HNSW | `m=16`, `ef_construct=128`, `on_disk=True` |
| Payload | `on_disk_payload=True` (payload not kept in RAM) |

Notes:
- `--skip-sparse` still creates the `bm25` vector slot. A dense-only smoke load can be upgraded in
  place by re-running without `--skip-sparse`; note that a Qdrant upsert replaces the whole point,
  so upserting an existing ID with `--skip-sparse` removes its `bm25` vector on that ID.
- `qdrant-client 1.21` `BinaryQuantization` has no `rescore` field (rescore is a query-time default);
  the script sets `rescore=True` on the config only if the installed client/server schema accepts it.
- Embedded local mode (`--local-path`) accepts the config but ignores quantization, HNSW,
  payload-index and search-param settings server-side; it is only for smoke tests, not production.

## 4. Payload schema and indexes

Payload per point (17 fields, no text):

```json
{
  "chunk_id": "144:fc450:00000",
  "book_id": 144,
  "collection": "hadith",
  "content_class": "hadith_collection",
  "unit_type": "hadith",
  "heading": "حديث 1 — كتاب الإيمان",
  "page_start": 1, "page_end": 2,
  "shamela_page_start": 10, "shamela_page_end": 11,
  "chunk_index": 0,
  "token_count": 41,
  "author": "ابن وهب",
  "author_death_hijri": 197,
  "category": "كتب السنة",
  "book_type_label": "كتاب",
  "has_footnotes": false
}
```

- `content_class`: chunk-level value when present (`hadith_collection`, `athar_collection`,
  `tafsir`, `hadith_commentary`, …), else the book's `approved_books.content_class`.
- `author_death_hijri`: `null` when `author_allowlist.death >= 99999` or `< 0` (living/unknown);
  falls back to `books.main_author_death_hijri` only if allowlist is absent.
- `token_count`: chunk body token count from the lean chunks DB (falls back to parquet
  `token_count`, which is the embedding-input token count including context prefix).
- `heading`: `null` when empty; `heading_path` stays in SQLite (not indexed in v1).
- `has_footnotes`: bool from the chunk's 0/1 flag.

Indexes created with `--create` (or rebuilt with `--recreate-payload-indexes`), all `on_disk=True`:

| Type | Fields |
|---|---|
| keyword | `collection`, `content_class`, `unit_type`, `author`, `category`, `book_type_label`, `chunk_id`, `heading` (default) |
| integer | `book_id`, `author_death_hijri`, `page_start`, `chunk_index` |
| bool | `has_footnotes` |
| text (optional) | `heading` only when `--heading-index text` is passed (word tokenizer, lowercase, no Arabic stemming) |

Recommendation for `heading`: keep the cheap **keyword** index for exact/display filtering and use
SQLite or BM25 for heading-like text; switch `heading` to a **text** index only if the API actually
runs full-text filters on `heading`. Only one index type per field.

## 5. Point IDs, idempotency, resume

- Deterministic point ID: `uuid5(uuid5(NAMESPACE_URL, "shamela-rag/approved-corpus/v1"), chunk_id)`.
  The same `chunk_id` always maps to the same UUID, so re-running `--upsert` overwrites in place and
  never duplicates points.
- Upsert batches use `wait=True`; batches are grouped per collection when a parquet batch spans
  collections. Interrupted runs can simply be restarted with the same command (resume-safe).
- Upsert does **not** garbage-collect points whose `chunk_id` disappeared from a new chunk build;
  for chunk-set changes use a fresh `--generation` (blue/green) instead of in-place upsert.
- An upsert replaces payload and all named vectors of the point. Re-upserting existing IDs with
  `--skip-sparse` therefore leaves them dense-only until a normal run restores `bm25`. Use
  `--skip-sparse` only for smoke tests or a deliberate dense-only collection, never as the final
  pass of a hybrid collection.

## 6. Sparse BM25 and text normalization

- Model: FastEmbed `SparseTextEmbedding(model_name="Qdrant/bm25", language="arabic", threads=4)`.
  `language=arabic` selects Arabic stopwords and the Snowball Arabic stemmer; IDF is computed by
  Qdrant via `Modifier.IDF` on the same collection.
- Sparse input is the **normalized body text**: script picks `lexical_text` -> `embed_text` -> `text`
  from the lean DB (first available) and applies `common.normalize_arabic` (strips diacritics,
  Quranic marks, dagger alif, tatweel `ـ`; collapses whitespace). The lean DB is expected to store
  only original `text`, so normalization happens at ingestion time.
- Dense vectors are the fp16 bytes from parquet decoded to float32 (`np.frombuffer(raw, dtype=np.float16).astype(np.float32)`);
  the embedding input (`embedding_text`, with book/heading context prefix) was already embedded on Kaggle.
- Query parity: normalize the query with the same `normalize_arabic`, use the same FastEmbed
  `Qdrant/bm25` + `language=arabic`, and call `query_embed` (not `embed`).
- Memory-bounded flow: parquet is streamed in `--batch-size` batches, chunk metadata is fetched by
  primary key in batches of 500, BM25 is generated per batch. Held state: batch + `seen` chunk_id set
  (~0.2 GB at 2M) + FastEmbed model. Dry-run additionally holds only the batch + seen set.

## 7. Quantization, rescoring, oversampling, fallback

Default: **1-bit binary quantization with rescoring on**.

- Binary side: 768 bits = 96 bytes/vector = **0.096 GB per 1M vectors**, kept in RAM.
- Original vectors (768-d, stored float32 by Qdrant by default = 3,072 bytes/vector) stay on disk
  and are read only for rescoring the oversampled candidate set.
- Queries must pass `SearchParams(quantization=QuantizationSearchParams(rescore=True, oversampling=3.0))`.
  `oversampling=3.0` means `3 x limit` candidates are preselected with binary scores and rescored
  with original vectors before returning `limit`. Rescoring is also Qdrant's built-in default for
  binary quantization, but pass it explicitly so query behavior does not depend on server defaults.
- Tune `oversampling` (2x–4x) with the eval set: higher = better recall, more disk reads and latency.

Fallback if BQ recall on Mizan-Embeddings-0.1B (768-d) is insufficient (BQ accuracy depends on the
embedding's component distribution; validate recall@10 against exact search on the eval queries):

| Option | Vector size | RAM if in RAM | Notes |
|---|---|---|---|
| Binary 1-bit (default) | 96 B | 0.144–0.192 GB (1.5–2M) | fastest; requires rescore; validate first |
| Binary 1.5-bit / 2-bit encoding (newer Qdrant, `encoding=one_and_half_bits` / `two_bits`) | 144 / 192 B | 0.22–0.38 GB | middle ground on servers that support it |
| TurboQuant 4-bit (`TurboQuantization(turbo=TurboQuantQuantizationConfig(bits=TurboQuantBitSize.BITS4))`, Qdrant >= 1.18; client 1.21 exposes it) | ~384 B (+ overhead) | ~0.58–0.77 GB | use 8-bit if needed; rescoring depends on bit width |
| Scalar INT8 (`ScalarQuantization(scalar=ScalarQuantizationConfig(type=ScalarType.INT8, quantile=0.99, always_ram=True))`) | 768 B | 1.15–1.54 GB | near-lossless fallback; supported on older Qdrant too |

To switch, change `build_quantization_config()` (or PATCH the collection config) and rebuild into a
new blue/green generation; re-run recall/latency checks before switching the alias.

## 8. Storage and RAM estimates (1.5–2M chunks)

Per-vector estimates; decimal GB. These are planning numbers, not measurements — verify after the
first full load with `GET /collections/{name}` (points_count, segments, quantization) and the
Qdrant volume size.

| Component | 1M | 1.5M | 2M | Location |
|---|---:|---:|---:|---|
| Binary quantized dense (96 B/pt) | 0.096 GB | 0.14 GB | 0.19 GB | **RAM** |
| Original dense, float32 (3,072 B/pt) | 3.07 GB | 4.61 GB | 6.14 GB | disk (`on_disk`) |
| HNSW graph (m=16, on disk) | ~0.13 GB | ~0.20 GB | ~0.26 GB | disk, mmap'd |
| Sparse BM25 postings (~60–100 unique stems/chunk) | ~0.7–1.3 GB | ~1.0–2.0 GB | ~1.3–2.6 GB | disk (`on_disk`) |
| Payload + payload indexes (keyword/int/bool, on disk) | ~0.5–0.8 GB | ~0.7–1.2 GB | ~0.9–1.6 GB | disk (`on_disk_payload`, indexes on disk) |
| **Qdrant total disk** | **~4.5–5.5 GB** | **~6.5–8.0 GB** | **~8.5–10.6 GB** | |
| Ingestion process (FastEmbed + batch + id set) | — | ~0.5–1.0 GB | ~0.8–1.5 GB | process RSS |

- Quantized dense vectors are the only dense data that must stay in RAM (~0.2 GB at 2M).
- RAM for the Qdrant server: 4 GB minimum, **8–16 GB recommended**, to cover mmap'd HNSW pages,
  payload-index caches, sparse IDF stats and optimizer headroom during HNSW/sparse index build.
- Provision a **20 GB+** volume for the Qdrant data (WAL, optimizer temp files, snapshots) and keep
  `data/shamela_pilot.sqlite` + `data/fc450_chunks.sqlite` as the separate text source of truth.
- If the server instead keeps original vectors in RAM (check the collection info), add 4.6–6.1 GB
  RAM or switch original vectors to float16 storage if supported by the server.
- Approximate per-collection share is proportional to pages; `books` is the largest (~50% of pages),
  then `hadith` (~23%), `hadith_studies` (~12%), `athar` (~8%), `tafsir` (~7%).

## 9. Ingestion workflow (after Kaggle embeddings)

Place the Kaggle parquet shards in one directory, e.g. `artifacts/approved_embeddings/`
(expected schema from `scripts/kaggle_embed_mizan.py`: `chunk_id, book_id, token_count, chunk_variant='fc450', embedding (fp16 bytes), dim=768, model, max_seq_length`). Wait until
`data/fc450_chunks.sqlite` and the shards are finalized; the script never writes to SQLite.

```bash
PY=python   # venv with requirements-shamela.txt installed
S=scripts/ingest_approved_qdrant.py
EMB=artifacts/approved_embeddings        # directory, file, or glob; multiple values allowed

# 1) Config + metadata + embedding coverage check (no Qdrant connection, no writes)
$PY $S --dry-run --embeddings "$EMB"

# 2) Create collections + payload indexes + aliases (no data needed)
$PY $S --qdrant-url http://localhost:6333 --qdrant-api-key "$QDRANT_API_KEY" --create

# 3) Small smoke ingestion into blue
$PY $S --qdrant-url http://localhost:6333 --create --upsert --limit 500 --collections hadith

# 4) Full blue ingestion (resume-safe: re-run the same command after any interruption)
$PY $S --qdrant-url http://localhost:6333 --embeddings "$EMB" --collections all --create --upsert

# 5) Green rebuild + atomic alias switch after validation
$PY $S --qdrant-url http://localhost:6333 --embeddings "$EMB" --collections all \
       --generation green --create --upsert --activate-alias

# Other operations
$PY $S --qdrant-url ... --collections hadith --generation blue --activate-alias   # rollback alias only
$PY $S --qdrant-url ... --collections all --recreate-payload-indexes             # heavy on a full collection
$PY $S --qdrant-url ... --skip-sparse --collections books --create --upsert      # dense-only test
$PY $S --local-path :memory: --embeddings "$EMB" --collections hadith --create --upsert --limit 500  # in-memory smoke test
```

FastEmbed uses `FASTEMBED_CACHE_PATH` (here `/tmp/fastembed_cache`) or `--sparse-cache-dir`; pass
`--threads N` to match the ingestion host. The API key can be passed with `--qdrant-api-key` or
`QDRANT_API_KEY`. Useful flags: `--batch-size` (default 256), `--limit` (0 = all), `--variant fc450`,
`--heading-index keyword|text`, `--collection-version v1`, `--generation blue|green`,
`--recreate-payload-indexes`, `--activate-alias`.

Error behavior: missing chunks DB / main DB / embedding files / collections and any chunk/vector/book
mismatch exit with code 2 and a clear message before upserting that batch. `--dry-run` tolerates
missing inputs (warnings, exit 0) but fails on malformed data (duplicate `chunk_id`, wrong dim/byte
length, book mismatch). Duplicate `chunk_id` across shards is always an error.

## 10. Query pattern (dense + sparse + RRF)

```python
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models
from common import normalize_arabic

client = QdrantClient(url="http://localhost:6333", api_key=QDRANT_API_KEY)
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25", language="arabic", threads=4)

q_norm = normalize_arabic(question)
q_sparse = next(iter(sparse_model.query_embed([q_norm])))
q_sparse = models.SparseVector(indices=q_sparse.indices.tolist(), values=q_sparse.values.tolist())
q_dense = embed_mizan(question)  # 768-d normalized float list, same model as corpus

qparams = models.SearchParams(
    quantization=models.QuantizationSearchParams(ignore=False, rescore=True, oversampling=3.0)
)
res = client.query_points(
    "approved_hadith_v1",  # always query the alias
    prefetch=[
        models.Prefetch(query=q_dense, using="dense", limit=100, params=qparams),
        models.Prefetch(query=q_sparse, using="bm25", limit=100),
    ],
    query=models.FusionQuery(fusion=models.Fusion.RRF),
    limit=10,
    with_payload=True,
)
# fetch text for [p.payload["chunk_id"] for p in res.points] from SQLite
```

Filters can use the payload indexes: e.g. `Filter(must=[FieldCondition(key="collection", match=MatchValue(value="hadith")), FieldCondition(key="author", match=MatchAny(any=[...]))])`; `collection` is redundant when querying a single collection but useful in cross-collection/federated queries and shared snapshots.

## 11. `quran` collection note (not Shamela)

`quran` is a separate, small collection built from **Tanzil external text** (phase 1.3 lists 0 books
/ 0 pages from Shamela). It is intentionally **not implemented** in `ingest_approved_qdrant.py`,
which only reads `approved_books` + `fc450` chunks. Planned shape: physical
`quran_v1_blue` -> alias `quran_v1`, same dense/sparse pattern (Mizan 768-d dense + `Qdrant/bm25`
`language=arabic` sparse with IDF), payload keyed by `surah`, `ayah`, `juz`, `hizb`, `page`,
`text_ref`/`surah_name` with keyword/integer indexes, no Shamela book/author fields. Build it with
a small dedicated script after Tanzil text is available; do not mix it into `books` or `tafsir`.

## 12. Validation and caveats

- **Tested (smoke, local mode):** `py_compile`, `--help`, dry-run against the real main DB
  (read-only) + fake lean chunks DB + fake parquet, in-memory/local-disk ingest of 6 points across
  all 5 collections, BM25 + dense search, payload fields (`author_death_hijri=null` for `99999`,
  `heading=null`, content-class fallback), idempotent rerun, blue/green generation + alias switch +
  rollback, `--skip-sparse`, `--limit`, `--recreate-payload-indexes`, `--create` only, duplicate and
  missing-input errors.
- **Full load verified (2026-12-29, local Qdrant 1.21.0):** 1,559,305 points across 5 collections
  (hadith 414,247 / athar 142,746 / tafsir 119,821 / hadith_studies 159,410 / books 723,081), all
  `green`, aliases `approved_*_v1`; `get_collection` shows `datatype=float16`, binary quantization
  with rescore, HNSW m=16/ef=128 on disk, payload on disk, 13 payload indexes. Server storage ~8.2GB,
  container RAM ~0.5GiB idle / ~1.5GiB during ingestion. Hybrid smoke queries (5 Arabic topics, all
  collections) returned relevant hits in ~74–529ms. Still pending: quantitative BQ recall@10 vs
  exact on the eval questions and full-corpus evaluation gold (current gold is pilot-based).
- **Chunk count / coverage:** dry-run reports `chunks_without_embedding` and `orphan_embeddings`
  from the actual parquet + lean DB; require both 0 before the full blue load.
- **Payload indexes** are created before upsert on an empty collection (fast). `--recreate-payload-indexes`
  on a populated collection deletes/rebuilds indexes and is expensive; avoid during serving.
- **Ordering:** `approved_books.collection` is authoritative; any book in another collection or any
  chunk/parquet `book_id` mismatch aborts ingestion rather than silently skipping.
- **Normalization parity:** ingestion strips diacritics/tatweel and collapses whitespace for BM25;
  no NFKC normalization is applied (same as `common.normalize_arabic` used in the pilot eval). If the
  query side ever changes normalization or FastEmbed `language`, rebuild the sparse side.
