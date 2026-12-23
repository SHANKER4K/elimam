"""
FastAPI server for the Islamic scholar agent.
Run: uvicorn server:app --reload
"""

import asyncio
import contextvars
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
import logfire

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

load_dotenv()

from api.chat import router as chat_router
from api.agui import router as agui_router
from api.sessions import router as sessions_router
from api.users import router as users_router
from api.messages import router as messages_router
from api.keys import router as keys_router
from api.providers import router as providers_router
from api.me_providers import router as me_providers_router
from api.isnad import router as isnad_router
from api.search import router as search_router
from db.connection import close_pool
from identity import AUTH_MODE, Unauthorized, is_protected_path, resolve_identity
from opik.integrations.otel import OpikSpanProcessor


# ── Logging ────────────────────────────────────────────────────────────────
# stdlib logging only; JSON lines to stdout so `docker compose logs backend`
# and the local uvicorn terminal both give greppable, timestamped, level-tagged
# records with per-request correlation from REQUEST_ID_CONTEXT.
# ponytail: no structlog/loguru/Sentry; add Sentry when you want push-notified
# failures. Tracing is logfire below, driven entirely by env.
REQUEST_ID_CONTEXT: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default="-"
)


class _RequestIdFilter(logging.Filter):
    """Injects the current request_id into every record so one request's logs
    can be grepped / correlated. Shares the contextvar with the middleware."""

    def filter(self, record):
        record.request_id = REQUEST_ID_CONTEXT.get()
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {
            "time": self.formatTime(record, "%Y-%m-%d T%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", "-"),
        }
        if record.exc_info and record.exc_info[0] is not None:
            payload["exc"] = self.formatException(record.exc_info)
        for k in ("method", "path", "status", "duration_ms", "tool", "n_messages"):
            v = getattr(record, k, None)
            if v is not None:
                payload[k] = v
        return json.dumps(payload, ensure_ascii=False, default=str)


def _configure_logging():
    fmt = JsonFormatter()
    handler = logging.StreamHandler()
    handler.setFormatter(fmt)
    handler.addFilter(_RequestIdFilter())

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())

    logging.getLogger("server").info("logging configured")


_configure_logging()


# ── FastAPI app ──────────────────────────────────────────────────────────────
logger = logging.getLogger("server")


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    close_pool()


app = FastAPI(title="Islamic Scholar API", lifespan=lifespan)

# ── Tracing (issue #19): Logfire cloud is the primary sink, env-driven ──────
# - LOGFIRE_TOKEN set                  -> spans ship to Logfire
# - OTEL_EXPORTER_OTLP_ENDPOINT set    -> spans ship over OTLP (today: Opik,
#   wired in docker-compose with its headers; this is also what gates
#   OpikSpanProcessor, the ID-propagation glue for cross-process traces)
# Neither set -> local no-op, exactly the pre-logfire-cloud behavior.
# ponytail: no psycopg2 DB spans - instrument_psycopg is psycopg3-only; upgrade
# path is opentelemetry-instrumentation-psycopg2 if DB query spans are needed.
logfire.configure(
    send_to_logfire=bool(os.environ.get("LOGFIRE_TOKEN")),
    environment=os.environ.get("ENVIRONMENT", "development"),
    additional_span_processors=[OpikSpanProcessor()]
    if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    else [],
)
# Content capture is deliberate (user decision on issue #19): prompts, answers
# and tool call arguments/results ARE shipped to the trace destinations - that
# is the debugging value of Logfire for an LLM app. Secrets are still safe:
# instrument_httpx does not capture headers (provider keys ride them), and
# api/keys.py never logs keys. Never set LOGFIRE_HTTPX_CAPTURE_ALL or
# OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_* - those would ship the headers.
logfire.instrument_pydantic_ai(include_content=True)
# Every provider request in _build_agent rides httpx - this gives per-request
# latency + token-usage spans for OpenAI/Anthropic/Groq/Mistral/DeepSeek/...
logfire.instrument_httpx()
logfire.instrument_fastapi(app)


# Registration order matters: Starlette wraps the most recently added
# middleware outermost. identity is registered first so request_logging wraps
# it, and its 401s are logged and carry an X-Request-ID like any response.
@app.middleware("http")
async def identity_middleware(request: Request, call_next):
    """The one gate for every non-public route. Identity comes from the signed
    X-User-* headers (set by the Next.js proxy) or the bot's shared secret, and
    lands on request.state - handlers never trust a body/path user_id."""
    path = request.url.path
    if not is_protected_path(path):
        return await call_next(request)

    # Imported here so identity.py stays importable without the DB stack.
    from api.users import get_or_create_user_by_telegram_id

    def _lookup(telegram_id: str) -> str:
        return get_or_create_user_by_telegram_id(telegram_id=telegram_id)["id"]

    try:
        # In a thread: the bot path queries the database, which can wait for a
        # free pooled connection and must not stall the event loop meanwhile.
        identity = await asyncio.to_thread(
            resolve_identity,
            request.headers,
            now=time.time(),
            user_secret=os.environ.get("USER_SHARED_SECRET", ""),
            bot_secret=os.environ.get("BOT_SHARED_SECRET", ""),
            lookup_telegram_user=_lookup,
        )
    except Unauthorized:
        if AUTH_MODE == "enforce":
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        # Temporary rollout aid: pre-migration clients still use body identity.
        logger.warning("auth_permissive_legacy_identity", extra={"path": path})
        return await call_next(request)

    request.state.identity = identity
    request.state.user_id = identity.user_id
    return await call_next(request)


@app.middleware("http")
async def request_logging(request: Request, call_next):
    """One JSON line per HTTP request, correlated by request_id. Accepts an
    inbound X-Request-ID (set by a reverse proxy) or mints one."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    token = REQUEST_ID_CONTEXT.set(request_id)
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        # Re-raise so the global handler below also sees it (and logs it once).
        raise
    finally:
        # Only log on the happy path here; exceptions log themselves with context.
        if "response" in locals():
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.info(
                "request",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status": getattr(response, "status_code", 0),
                    "duration_ms": duration_ms,
                },
            )
        REQUEST_ID_CONTEXT.reset(token)
    response.headers["X-Request-ID"] = request_id
    return response


# Added last on purpose: Starlette wraps the most recently added middleware
# outermost, so CORS stays outside identity and 401s reach the browser with
# CORS headers attached.
app.add_middleware(
    CORSMiddleware,
    # ponytail: an empty FRONTEND_ORIGIN means no cross-origin browser access -
    # the desired end state, since the Next proxy is the only browser entry.
    allow_origins=[o for o in os.environ.get("FRONTEND_ORIGIN", "").split(",") if o],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Last resort: log the traceback WITH request context, return a clean 500.
    Guards against leaking internals to clients."""
    logger.error(
        "unhandled_exception",
        exc_info=exc,
        extra={"method": request.method, "path": request.url.path},
    )
    return JSONResponse(status_code=500, content={"detail": "Internal Server Error"})


app.include_router(chat_router)
app.include_router(agui_router)
app.include_router(sessions_router)
app.include_router(users_router)
app.include_router(messages_router)
app.include_router(keys_router)
app.include_router(providers_router)
app.include_router(me_providers_router)
app.include_router(search_router)
app.include_router(isnad_router)
