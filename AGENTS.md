# Elimam — Islamic scholar app (monorepo)

FastAPI backend + local Qdrant search over the curated Shamela4 corpus + Postgres + aiogram Telegram bot.

## Stack

- FastAPI app is `server.py` at the **repo root**; routers in `api/` (chat, agui, search, users, sessions, keys, messages, providers, me_providers). Run `uvicorn server:app` from the repo root.
- Search is the `retrieval/` package only:
  - collections: `quran`, `hadith`, `athar`, `tafsir`, `hadith_studies`, `books`; query aliases `approved_<collection>_v1`.
  - dense: `ALJIACHI/Mizan-Embeddings-0.1B` (768-d) via `EMBEDDING_URL` (`/embed`, compose service `embedding` at `:8082`).
  - sparse: FastEmbed `Qdrant/bm25`, `language=arabic`, IDF modifier.
  - hybrid: dense + sparse RRF; **no reranker** (Jev/TEI rerank removed).
  - text: SQLite `fc450_chunks.sqlite` + book metadata `shamela_pilot.sqlite`, mounted read-only at `/data/shamela` and joined by `chunk_id`; Qdrant payload has metadata only.
  - normalization: `retrieval/normalize.py::normalize_arabic` — must match indexed `fc450` text; no alef folding.
- Qdrant 1.21 runs locally in compose service `qdrant` (`127.0.0.1:6333`), storage `research/shamela4/shamela_rag/data/qdrant_storage/`; no Qdrant Cloud.
- Mizan embedding service is `services/mizan/` in compose service `embedding` (`127.0.0.1:8082`), model cache mounted from `models/mizan`.
- Postgres is external (`DATABASE_*` in `.env`, currently Supabase); raw psycopg2 SQL in `api/*.py`; no DDL/migrations here. Schema source of truth is the external frontend repo.
- Telegram bot in `telegram_bot/`; HTTP-only to backend. nginx proxies `api.elimam.com`; omniroute runs on `127.0.0.1:20128`.

## Retrieval code map

- `retrieval/retrieve.py` — `Retrieval` class: lazy Qdrant client, Mizan HTTP client, BM25, filter builder, dense/sparse/hybrid query, SQLite enrichment, quran lookup, `by_book`.
- `retrieval/store.py` — read-only SQLite access (`ChunkStore`), book metadata, fuzzy title/category lookup.
- `retrieval/normalize.py` — index-compatible normalization.
- `retrieval/schemas.py` — `SearchRequest`, `QuranFilters`, `ShamelaFilters`, `QuranId`.
- `retrieval/tools.py` — agent tools: `search`, `get_chunk`, `get_quran`, `find_book`, `find_category`.
- `retrieval/citations.py` + `passage.py` — citation tags `<quran>`, `<hadith>`, `<athar>`, `<tafsir>`, `<book>`, `<study>`, `<isnad>` resolved by `ids` (chunk_id; surah:ayah for quran).
- `retrieval/isnad.py` + `isnad_men.py` + `isnad_reader.py` + `isnad.sqlite`/`isnad_links.csv` — isnad drawings (`draw`, `get_isnad`): legacy hadith-kg chains for old ids and text-reader extraction for any narration (new fc450 chunk ids, athar, tafsir, books, hadith_studies). Public route `api/isnad.py` (`/isnad?ids=&of=`), tool `get_isnad` in chat/MCP; data/scripts rebuilt by `scripts/build_isnad_db.py`, `match_isnads.py`, `check_isnad_men.py`.
- `research/shamela4/` — research reports, pipeline scripts, SQLite, Qdrant storage, embeddings (large files ignored by git).
- `services/mizan/` — FastAPI `/embed`, `/health` wrapper for Mizan.

## Running

```bash
docker compose up -d                 # backend + qdrant + embedding + bot + nginx + omniroute
docker compose up -d --build backend # after code changes
docker compose logs -f backend
curl -H 'Host: api.elimam.com' http://127.0.0.1/chat/health
```

`backend` gets env explicitly from compose (`QDRANT_URL=http://qdrant:6333`, `EMBEDDING_URL=http://embedding:80`, `SHAMELA_DATA_DIR=/data/shamela`); `.env` also mounts read-only. For host `uvicorn`, `.env` points to `127.0.0.1:6333` / `127.0.0.1:8082`.

## Tests

Use the backend image (has all deps + pytest), mounting the repo:

```bash
docker run --rm -v "$PWD:/app" -w /app elimam:latest python -m pytest -q
```

No services needed for: `test_retrieval`, `test_store`, `test_citations`, `test_isnad`, `test_match_isnads`, `test_tool_presenter`, `test_agui_events`, `test_agui_route`, `test_bot_client_calls`, `test_bot_states`, `test_identity`, `test_me_providers`, `test_provider_url_safety`, `test_providers_guard`, `test_route_coverage`, `test_no_blocking_db_in_async_routes`.
`test_chat_*`, `test_session_rows`, `test_small_cleanups` need a disposable Postgres; never point them at production. Live retrieval needs compose services + corpus data.

## Import-time and auth gotchas

- Importing `retrieval` is free; Qdrant client, FastEmbed BM25, Mizan HTTP client and SQLite store are lazy (`cached_property`). Calling `retrieve`/tools needs Qdrant + Mizan + SQLite.
- `api/chat.py` reads `./skills/turath-index-skill.md` relative to cwd — run from repo root.
- `api/chat.py` builds the toolset `[get_quran, get_chunk, get_isnad, find_book, find_category, search]`; `server_mcp.py` exposes the same tools.
- Auth: protected routes use `identity_middleware`; trusted callers are Next.js proxy (HMAC `X-User-*`) or bot (`X-Bot-Secret` + `X-Telegram-Id`). Public: `/chat`, `/chat/health`, `/providers`, `/isnad`, `/docs`, `/openapi.json`, `/redoc`. Never accept identity from request body. API provider keys in Postgres are encrypted with `ENCRYPTION_MASTER_KEY`.
- `POST /chat` and `/chat/web` stream SSE; `CitationStream` resolves tags live and `render_citations` canonicalizes persisted answers. `POST /search/*` routes accept `rerank_pool`/`?rerank=` for old clients but ignore them.
- `api/agui.py` serves AG-UI; server owns history; only new messages persisted.

## Config/docs

- `README.md` — runbook, API reference, env vars.
- `.env.example` — env keys (no secrets).
- `skills/turath-index-skill.md` — LLM system prompt, collection/filter/citation rules.
- `research/shamela4/README.md` — corpus selection, data layout, rebuild steps, eval notes.
