# Elimam Telegram Bot

Thin Telegram interface for the Elimam FastAPI backend. It never touches the
database: every operation is an HTTP call to the backend, authenticated with
`X-Bot-Secret` (shared with the backend) and `X-Telegram-Id` (the caller).

## Commands

- `/start`: welcome; a user without a session is sent to `/model`.
- `/model`: choose a provider (or add a custom one), enter its API key, then a
  model and a thinking level. Saved on the active session.
- `/reset`: close the active session and start a new one with the same model.
- `/stop`: stop the answer being generated.
- `/providers`: sync or delete the provider connections on your account.
- `/help`: the command list.

Any other text is a question, sent to `POST /chat` as `{"message": "..."}` and
answered from its SSE stream. Research steps show in one status message.

## Configuration

Providers and models come from the backend (`GET /providers`, `/me/providers`),
not from this folder. Environment: `TELEGRAM_BOT_TOKEN`, `BOT_SHARED_SECRET`,
`BACKEND_URL`; the backend paths in `app/config.py` can be overridden with
`BACKEND_*_PATH` variables.
