# Elimam Telegram Bot

Thin Telegram interface for the Elimam FastAPI backend. The bot never touches the
database: every operation goes through the backend.

## Flow

- `/start` starts setup when the user has no active session: choose a provider, enter
  an API key, choose a model, then a variant (`low`, `high`, `max`). Otherwise it says
  welcome back.
- `/model` changes the provider, model or key, or adds a custom OpenAI/Anthropic-compatible
  endpoint.
- `/providers` lists the user's connections, with sync and delete buttons.
- `/reset` starts a new conversation with the same model. `/stop` stops the answer being
  generated. `/help` lists the commands.
- Any other text is sent to `POST /chat` as `{ "message": "..." }`. While the model
  searches, one status message shows progress; it is deleted when the answer arrives.

## Provider configuration

Providers and their models come from the backend catalog (`GET /providers`, stored in the
database). There is nothing to configure in the bot.

## Backend contract

Bot requests carry `X-Bot-Secret` and, for a user, `X-Telegram-Id`. Paths can be
overridden with the `BACKEND_*_PATH` variables in `app/config.py`.

- `GET /users/telegram/{telegram_id}`, `POST /users/add`
- `GET /sessions/active/user/{user_id}`, `POST /sessions/add`,
  `PUT /sessions/{session_id}/model`, `POST /sessions/reset/{user_id}`
- `GET /providers`, `GET /keys/{user_id}/{provider}/exists`
- `/me/providers` (connect, custom, update, sync, delete)
- `POST /chat` -> SSE (`text_delta`, `tool`, `error`, `done`, ...)
