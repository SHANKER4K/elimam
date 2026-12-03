"""Bot fixes #60 #70-#76, driven through the real aiogram dispatcher.

Telegram is replaced by a recording session; the backend by AsyncMocks.
"""

import asyncio
import datetime
import json
import pathlib
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("aiogram")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "telegram_bot"))

import httpx  # noqa: E402
from aiogram import Bot, Dispatcher  # noqa: E402
from aiogram.client.session.base import BaseSession  # noqa: E402
from aiogram.fsm.storage.base import StorageKey  # noqa: E402
from aiogram.fsm.storage.memory import MemoryStorage  # noqa: E402
from aiogram.methods import AnswerCallbackQuery, DeleteMessage, EditMessageText, SendMessage  # noqa: E402
from aiogram.types import CallbackQuery, Chat, Message, Update, User  # noqa: E402

from app.backend import BackendClient, BackendError, BackendStreamError  # noqa: E402
from app.handlers import chat, commands, model, reset, start  # noqa: E402
from app.states import ModelChange  # noqa: E402

USER = User(id=7, is_bot=False, first_name="U")
CHAT = Chat(id=7, type="private")
NOW = datetime.datetime(2026, 1, 1)


class Recorder(BaseSession):
    """Answers every Bot API call with a plausible object and records it."""

    def __init__(self):
        super().__init__()
        self.calls = []

    async def make_request(self, bot, method, timeout=None):
        self.calls.append(method)
        if isinstance(method, (SendMessage, EditMessageText)):
            return Message(message_id=len(self.calls), date=NOW, chat=CHAT, text=method.text).as_(bot)
        return True

    async def stream_content(self, *a, **k):  # pragma: no cover
        raise NotImplementedError

    async def close(self):
        pass

    def texts(self):
        return [m.text for m in self.calls if isinstance(m, (SendMessage, EditMessageText))]


def _dispatcher(backend):
    dp = Dispatcher(storage=MemoryStorage())
    # Same order as app/main.py.
    for router in (chat.stop_router, commands.router, start.router, model.router, reset.router, chat.router):
        router._parent_router = None
        dp.include_router(router)
    settings = SimpleNamespace(
        user_lookup_path="/u/{telegram_id}", providers_path="/p", active_session_path="/s/{user_id}",
        chat_path="/chat",
    )
    dp["backend"], dp["settings"] = backend, settings
    return dp


def _text(text, update_id=1):
    return Update(update_id=update_id, message=Message(
        message_id=update_id, date=NOW, chat=CHAT, from_user=USER, text=text))


def _press(data, update_id=1):
    return Update(update_id=update_id, callback_query=CallbackQuery(
        id="cb", from_user=USER, chat_instance="ci", data=data,
        message=Message(message_id=99, date=NOW, chat=CHAT, text="menu")))


def _run(backend, *updates, state=None, data=None):
    async def main():
        dp = _dispatcher(backend)
        session = Recorder()
        bot = Bot(token="42:TEST", session=session)
        key = StorageKey(bot_id=bot.id, chat_id=CHAT.id, user_id=USER.id)
        if state:
            await dp.storage.set_state(key, state)
            await dp.storage.set_data(key, data or {})
        for update in updates:
            await dp.feed_update(bot, update)
        return session, await dp.storage.get_state(key)

    return asyncio.run(main())


def test_a_command_during_key_entry_is_not_saved_as_the_key():
    """#70"""
    backend = AsyncMock()
    session, state = _run(backend, _text("/help"), state=ModelChange.update_api_key,
                          data={"provider": "opencode"})
    backend.update_provider.assert_not_awaited()
    assert any("/providers" in t for t in session.texts()), "/help still answered"
    assert state == ModelChange.update_api_key.state


def test_the_optional_custom_key_can_be_skipped():
    """#70"""
    backend = AsyncMock()
    backend.add_custom_provider.return_value = {"id": "c1", "name": "Mine", "models": []}
    _run(backend, _press("skip_key"), state=ModelChange.custom_api_key,
         data={"custom_name": "Mine", "custom_url": "https://x.test/v1", "custom_style": "openai_compatible"})
    assert backend.add_custom_provider.await_args.kwargs["api_key"] is None


def test_help_lists_the_commands_and_providers_answers():
    """#71"""
    backend = AsyncMock()
    backend.list_my_providers.return_value = {"connections": [{"id": "c1", "name": "OpenCode"}]}
    session, _ = _run(backend, _text("/help"), _text("/providers", 2))
    help_text, providers_text = session.texts()
    assert "/model" in help_text and "Paypal" in help_text
    assert "مزودي الخدمة" in providers_text


@pytest.mark.parametrize("action,method", [("sync", "sync_provider"), ("delete", "delete_provider")])
def test_provider_buttons_run_their_action(action, method):
    """#72"""
    backend = AsyncMock()
    _run(backend, _press(f"manage_provider:{action}:c1"))
    getattr(backend, method).assert_awaited_once_with("7", "c1")


def test_a_raw_backend_body_is_not_shown():
    """#76"""
    backend = AsyncMock()
    backend.sync_provider.side_effect = BackendError("Backend returned 500: Traceback at 10.0.0.5")
    session, _ = _run(backend, _press("manage_provider:sync:c1"))
    alert = next(m for m in session.calls if isinstance(m, AnswerCallbackQuery))
    assert "10.0.0.5" not in alert.text and "Backend returned" not in alert.text

    backend.sync_provider.side_effect = BackendError("Backend returned 400: {...}", "المفتاح غير صالح")
    session, _ = _run(backend, _press("manage_provider:sync:c1"))
    alert = next(m for m in session.calls if isinstance(m, AnswerCallbackQuery))
    assert "المفتاح غير صالح" in alert.text


def test_start_sets_up_a_user_the_middleware_already_created():
    """#60"""
    backend = AsyncMock()
    backend.find_user.return_value = {"id": "u1"}
    backend.get_active_session.return_value = None
    backend.fetch_providers.return_value = {"opencode": {"models": {}}}
    session, state = _run(backend, _text("/start"))
    assert state == start.Setup.provider.state
    assert "مجددا" not in session.texts()[0]


def _stream_backend(*events):
    async def stream_chat(**_kwargs):
        for event in events:
            if isinstance(event, Exception):
                raise event
            yield event

    backend = AsyncMock()
    backend.stream_chat = stream_chat
    return backend


def test_tool_progress_is_one_status_message_deleted_before_the_answer(monkeypatch):
    """#75"""
    monkeypatch.setattr(chat, "STATUS_EVERY", 0)
    backend = _stream_backend(("tool", "بحث: الصيام"), ("tool", "تفسير: 2:183"), ("text", "الجواب"))
    session, _ = _run(backend, _text("سؤال"))
    sends = [m for m in session.calls if isinstance(m, SendMessage)]
    assert len(sends) == 2, "one status message, one answer"
    assert any(isinstance(m, EditMessageText) for m in session.calls)
    delete = next(i for i, m in enumerate(session.calls) if isinstance(m, DeleteMessage))
    assert delete < session.calls.index(sends[-1])
    assert "الجواب" in sends[-1].text


def test_a_failed_status_update_does_not_lose_the_answer(monkeypatch):
    """#75"""
    class Flaky(chat._Status):
        async def show(self, label):
            self.message = SimpleNamespace(answer=AsyncMock(side_effect=RuntimeError("429")))
            await super().show(label)

    monkeypatch.setattr(chat, "_Status", Flaky)
    session, _ = _run(_stream_backend(("tool", "بحث"), ("text", "الجواب")), _text("سؤال"))
    assert any("الجواب" in t for t in session.texts())


def test_the_stream_error_reason_reaches_the_user():
    """#74"""
    session, _ = _run(_stream_backend(BackendStreamError("x", "رصيد المزود غير كاف")), _text("سؤال"))
    assert any("رصيد المزود غير كاف" in t for t in session.texts())


def test_the_client_turns_an_error_event_into_a_stream_error():
    """#74"""
    body = 'event: text_delta\ndata: {"text": "a"}\n\nevent: error\ndata: ' + json.dumps(
        {"message": "provider said no"}) + "\n\n"
    client = BackendClient("http://b", "secret")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, text=body)))

    async def main():
        got = []
        with pytest.raises(BackendStreamError) as exc:
            async for item in client.stream_chat(
                path="/chat", message="q", telegram_id="7", username=None, display_name=None
            ):
                got.append(item)
        return got, exc.value

    got, exc = asyncio.run(main())
    assert got == [("text", "a")] and exc.detail == "provider said no"


def test_long_answers_split_into_valid_pieces():
    """#73: every piece fits and none ends in a dangling escape."""
    session, _ = _run(_stream_backend(("text", "a." * 3000 + "\n\n" + "**ب** " * 2000)), _text("سؤال"))
    pieces = [m.text for m in session.calls if isinstance(m, SendMessage)]
    assert len(pieces) > 1
    for piece in pieces:
        assert len(piece.encode("utf-16-le")) // 2 <= 4096
        trailing = len(piece) - len(piece.rstrip("\\"))
        assert trailing % 2 == 0
