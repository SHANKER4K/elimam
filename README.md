# Elimam — Islamic Scholar API

FastAPI backend for **Elimam**, a source-grounded Islamic research assistant. It
exposes a pydantic-ai chat agent over the curated **Shamela4** corpus in local
Qdrant, with Postgres for users/sessions/keys, plus a thin aiogram Telegram bot
that talks to it over HTTP.

## Retrieval stack (current)

The old GATE-AraBert / TEI-reranker / Qdrant Cloud stack was replaced by the
curated corpus in [`research/shamela4/`](research/shamela4/README.md):

| Layer | Implementation |
| --- | --- |
| Corpus | 198 approved Ahl al-Sunnah/Salaf authors, 2,438 Shamela4 books, 1,565,541 indexed chunks/vectors |
| Collections | `quran` (6,236 verses), `hadith`, `athar`, `tafsir`, `hadith_studies`, `books`; isnad drawing via `/isnad` (hadith-kg legacy DB + text reader for any narration) |
| Dense | `ALJIACHI/Mizan-Embeddings-0.1B` (768-d), served by compose service `embedding` at `:8082` |
| Sparse | FastEmbed `Qdrant/bm25`, `language=arabic`, IDF modifier |
| Fusion | Hybrid dense + sparse with RRF; **no reranker** (Jev/TEI rerank removed) |
| Vector DB | Local Qdrant 1.21 via compose service `qdrant` (`127.0.0.1:6333`, storage `research/shamela4/shamela_rag/data/qdrant_storage/`) |
| Text | Stored in SQLite (`fc450_chunks.sqlite` + `shamela_pilot.sqlite`), mounted read-only at `/data/shamela` and joined by `chunk_id` after Qdrant search |
| Aliases | `approved_<collection>_v1` (query aliases, never physical blue/green names) |

Qdrant stores dense vectors as `float16` plus 1-bit binary quantization (rescore
on) and sparse BM25; payload carries filter metadata only, not text.

## Stack

| Layer | Tech |
| --- | --- |
| API | FastAPI + uvicorn (`server:app`) |
| Agent | pydantic-ai (+ `pydantic-ai-harness`: compaction), multi-provider (OpenAI, Anthropic, Groq, Google, DeepSeek, xAI, OpenRouter, Mistral, local omniroute) |
| Vector search | Local Qdrant (`:6333`) + Mizan embeddings (`:8082`) + FastEmbed BM25 |
| DB | Postgres (external, Supabase/Neon or local — `DATABASE_*` env), raw psycopg2 SQL; no ORM/migrations here |
| Bot | aiogram, polling |
| Observability | stdlib JSON-lines logging (`request_id`), Logfire + Opik OTLP spans |
| Proxy | nginx (`:80/:443`), omniroute (`127.0.0.1:20128`) |

Schema source of truth is the external frontend repo (`../frontend/src/db/schema.ts`).
This service never runs DDL.

## Monorepo layout

- `server.py` — FastAPI app (run from repo root)
- `api/` — routers: `chat`, `users`, `sessions`, `keys`, `messages`, `providers`, `me_providers`, `search`, `agui`
- `retrieval/` — the only search layer (`Retrieval`, tools, filters, citations, SQLite store, isnad readers/drawings)
- `identity.py` — auth resolution (pure module, unit-testable)
- `db/connection.py` — psycopg2 pool (only file in `db/`)
- `skills/turath-index-skill.md` — LLM system prompt + collection/filter/citation docs
- `services/mizan/` — FastAPI wrapper around Mizan-Embeddings-0.1B (`/embed`, `/health`)
- `telegram_bot/` — aiogram bot (HTTP-only, never touches DB)
- `server_mcp.py` — MCP server (FastMCP "El Imam") over the same `retrieval` tools
- `research/shamela4/` — research reports, full ingestion pipeline, SQLite DBs and Qdrant storage (data/embeddings ignored by git)
- `tests/`, `scripts/`, `diagrams/`, `docs/`, `nginx/`, `certbot/`

## Prerequisites

- Docker Compose
- External Postgres reachable through `.env` (`DATABASE_*`); Supabase is what
  the current deployment uses
- `.env` secrets: `TELEGRAM_BOT_TOKEN`, `BOT_SHARED_SECRET`,
  `ENCRYPTION_MASTER_KEY` (plus `USER_SHARED_SECRET`, `FRONTEND_ORIGIN` for web)
- Qdrant storage and the Mizan model are already in the repo tree
  (`research/shamela4/shamela_rag/data/qdrant_storage/`, `models/mizan/`)
- If `research/shamela4/shamela_rag/data/` is absent on a fresh machine, restore
  it from backup or rebuild with [`research/shamela4/README.md`](research/shamela4/README.md)

## Quickstart

### 1. Configure

```bash
cp .env.example .env   # fill secrets + DATABASE_*
```

Relevant env:

```dotenv
# Host-side local Qdrant (compose backend hardcodes http://qdrant:6333)
QDRANT_URL=http://localhost:6333
# Host-side Mizan service (compose backend hardcodes http://embedding:80)
EMBEDDING_URL=http://localhost:8082

DATABASE_HOST=localhost
DATABASE_USER=
DATABASE_NAME=
DATABASE_PASSWORD=
DATABASE_PORT=5432
DATABASE_SSLMODE=disable
BOT_SHARED_SECRET=
USER_SHARED_SECRET=
ENCRYPTION_MASTER_KEY=
TELEGRAM_BOT_TOKEN=
FRONTEND_ORIGIN=
AUTH_MODE=permissive
LOGFIRE_TOKEN=
ENVIRONMENT=development
OTEL_EXPORTER_OTLP_ENDPOINT=
OTEL_EXPORTER_OTLP_HEADERS=
LOG_LEVEL=INFO
```

### 2. Run

```bash
docker compose up -d --build   # backend + qdrant + embedding + bot + nginx + omniroute
docker compose logs -f backend
curl -H 'Host: api.elimam.com' http://127.0.0.1/chat/health
```

The backend has no published port by design; nginx proxies to it and the
Telegram bot reaches it on the compose network as `http://backend:8000`. Local
services: Qdrant `127.0.0.1:6333`, Mizan `127.0.0.1:8082`.

```bash
docker compose up -d qdrant embedding   # only vector services
docker compose restart backend          # after env/code changes (or rebuild)
```

### 3. Corpus / Qdrant

Collections live in local Qdrant behind aliases:

| Alias | Points | Source |
| --- | ---: | --- |
| `approved_quran_v1` | 6,236 | Tanzil verses (exported, re-embedded with Mizan) |
| `approved_hadith_v1` | 414,247 | Hadith units |
| `approved_athar_v1` | 142,746 | Athar units |
| `approved_tafsir_v1` | 119,821 | Tafsir sections |
| `approved_hadith_studies_v1` | 159,410 | Hadith commentaries/sciences units/sections |
| `approved_books_v1` | 723,081 | Remaining books |

Ingestion, curation and rebuild commands are documented in
[`research/shamela4/README.md`](research/shamela4/README.md) and
`research/shamela4/shamela_rag/artifacts/QDRANT_INGESTION_PLAN.md`.
Query/citation code joins text from `fc450_chunks.sqlite` by `chunk_id`; never
change the normalization (`retrieval/normalize.py`) without re-indexing.

## API reference

Base: nginx (`Host: api.elimam.com`). Interactive docs: `/docs`, `/openapi.json`.

Auth: every non-public route goes through `identity_middleware` (`identity.py`).
Callers are either the Next.js proxy (`X-User-Id` + `X-User-Timestamp` +
`X-User-Signature = hex(hmac_sha256(USER_SHARED_SECRET, "{id}:{ts}"))`, 300 s
window) or the bot (`X-Bot-Secret: BOT_SHARED_SECRET` + `X-Telegram-Id`).
Public paths: `/chat`, `/chat/health`, `/providers`, `/isnad`, `/docs`, `/openapi.json`,
`/redoc`.

| Router | Endpoints |
| --- | --- |
| `POST /chat` | bot chat, body `{message}` only; SSE stream; resolves user/active session/model/key server-side |
| `POST /chat/web` | web chat `{message, model_name, model_provider, model_variant, session_id, user_provider_id?}`; SSE; persists pydantic-ai messages |
| `POST /chat/agui` | same agent over AG-UI; threadId = session UUID; `forwardedProps` = provider/model config |
| `GET /chat/health` | liveness |
| `POST /search/dense_search`, `/sparse_search`, `/hybrid_search` | `{collection, query_text (Arabic), top_k ≤ 100, filters?, rerank_pool ≤ 500}`; returns full enriched Qdrant points; `rerank_pool` and `?rerank=` are accepted for compatibility but ignored (RRF only) |
| `GET /isnad?ids=<chunk_id|legacy_id>&of=<words>` | public isnad drawing `{source (Mermaid), shown, total, covers?, read?, of?}`; 404 when no readable isnad. Serves the UI tree button and `<isnad>` tags. |
| `GET /providers` | public provider catalog (DB-backed, cached) |
| `/me/connections`, `/users`, `/sessions`, `/messages`, `/keys` | user/provider/session/key CRUD (see previous API docs in code/docstrings) |

SSE framing: `event: <type>\ndata: <json>\n\n` (`api/chat.py::sse`).

## Retrieval

`retrieval/` is the only search layer. All query text is normalized with
`retrieval/normalize.py::normalize_arabic` — the exact function used to build
the `fc450` index (strip diacritics/Quranic marks/tatweel + collapse whitespace;
no alef folding).

- **Dense:** Mizan-Embeddings-0.1B via `EMBEDDING_URL/embed` → Qdrant `dense`
- **Sparse:** FastEmbed `Qdrant/bm25` (`language=arabic`) → Qdrant `bm25` with IDF
- **Hybrid:** RRF fusion of dense + sparse; no cross-encoder/Jev rerank
- **Agent tools:** `search` (hybrid over one collection), `get_chunk` (full text
  by `ids`), `get_quran` (`surah:ayah`), `get_isnad` (chains/narrators of a
  narration), `find_book` (fuzzy title over approved books), `find_category`
- **Filters:** `quran{surah_number, surah, ayah_number}`; all other collections
  `{book_id, author, category, book_type_label, has_footnotes}`
- **Citations:** `<quran id="2:255">`, `<hadith id="chunk_id">`,
  `<athar id="chunk_id">`, `<tafsir id="chunk_id">`, `<book id="chunk_id">`,
  `<study id="chunk_id">`, `<isnad id="chunk_id"/>`; `citations.py` resolves them
  against SQLite/Qdrant (isnad via `retrieval.isnad`/`isnad.draw`) and drops
  unknown ids while keeping the model's words. Legacy tags/ids (e.g.
  `bukhari:1.0`, `<sunnah>`) remain accepted for old notes and messages.

The agent answers only from retrieved sources, otherwise:
*"لم أجد معلومات كافية في المصادر المتاحة."* The system prompt is
`skills/turath-index-skill.md`; the same tools are exposed over MCP in
`server_mcp.py`.

## Telegram bot (`telegram_bot/`)

Thin aiogram interface — HTTP to the backend only, never the DB. Own
venv/pyproject; `app/config.py::Settings.from_env()` requires
`TELEGRAM_BOT_TOKEN` + `BOT_SHARED_SECRET` (paths/URLs overridable via
`BACKEND_*` env). Flow: `/start` → lookup user → provider/key/model/variant →
`POST /chat` (SSE). `/reset` recreates the session.

## Testing

Tests run with the project dependencies (`requirements.txt` + pytest; use the
backend image or a local venv):

```bash
docker run --rm -v "$PWD:/app" -w /app elimam:latest python -m pytest -q
```

- **No services:** `test_retrieval`, `test_store`, `test_citations`,
  `test_tool_presenter`, `test_agui_events`, `test_agui_route`,
  `test_bot_client_calls`, `test_bot_states`, `test_identity`,
  `test_me_providers`, `test_provider_url_safety`, `test_providers_guard`,
  `test_route_coverage`, `test_no_blocking_db_in_async_routes`, ...
- **Need Postgres** (do not run against production): `test_chat_*`,
  `test_session_rows`, `test_small_cleanups`.
- **Need live Qdrant + Mizan + SQLite** (manual/end-to-end): use
  `docker exec backend python -c "..."` or `POST /search/hybrid_search`.

## Research

[`research/shamela4/`](research/shamela4/README.md) holds the complete research
trail and the reproducible pipeline: selection of 198 approved authors and
2,438 books, units v2 extraction, `fc450` chunking, context-prefixed Mizan
embeddings, local Qdrant ingestion, pilot evaluations, and all reports/logs.
Large generated data (SQLite DBs, embeddings, Qdrant storage, raw pages) is
gitignored and lives in `research/shamela4/shamela_rag/data/`.
