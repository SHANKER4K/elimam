"""Real updates through the bot's dispatcher (main.build_dispatcher); Telegram
and the backend are faked, so no token or network is needed."""

import asyncio
import datetime
import pathlib
import sys

import pytest

pytest.importorskip("aiogram")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "telegram_bot"))

from aiogram import Bot  # noqa: E402
from aiogram.client.session.base import BaseSession  # noqa: E402
from aiogram.types import CallbackQuery, Chat, Message, Update, User  # noqa: E402

from app.config import Settings  # noqa: E402
from app.main import build_dispatcher  # noqa: E402
from app.states import ModelChange  # noqa: E402

# Routers are module-level objects and attach to one dispatcher only.
DP = build_dispatcher()
USER = User(id=7, is_bot=False, first_name="U")
CHAT = Chat(id=1, type="private")


class FakeTelegram(BaseSession):
    def __init__(self):
        super().__init__()
        self.sent: list[str] = []

    async def close(self):
        pass

    async def stream_content(self, *args, **kwargs):
        yield b""

    async def make_request(self, bot, method, timeout=None):
        text = getattr(method, "text", None)
        if text is not None:
            self.sent.append(text)
        if type(method).__name__ in {"SendMessage", "EditMessageText"}:
            return Message(message_id=99, date=datetime.datetime.now(), chat=CHAT, text=text)
        return True


class FakeBackend:
    def __init__(self):
        self.calls: list[tuple] = []

    async def find_user(self, telegram_id, path_template):
        return {"id": "u1"}

    async def reset_session(self, **kwargs):
        self.calls.append(("reset_session",))

    async def connection_for_provider(self, telegram_id, provider):
        return {"id": "c1"}

    async def update_provider(self, telegram_id, connection_id, body):
        self.calls.append(("update_provider", body["api_key"]))

    async def add_custom_provider(self, telegram_id, name, base_url, api_style, api_key=None):
        self.calls.append(("add_custom_provider", api_key))
        return {"id": "c2", "name": name, "models": [{"modelId": "m", "variants": ["low"], "enabled": True}]}

    async def list_my_providers(self, telegram_id):
        return {"connections": [{"id": "c1", "name": "Acme"}]}

    async def sync_provider(self, telegram_id, connection_id):
        self.calls.append(("sync_provider", connection_id))

    async def delete_provider(self, telegram_id, connection_id):
        self.calls.append(("delete_provider", connection_id))


class Harness:
    def __init__(self):
        self.telegram = FakeTelegram()
        self.bot = Bot("1:a", session=self.telegram)
        self.backend = FakeBackend()
        self.dp = DP
        self.dp["backend"] = self.backend
        self.dp["settings"] = Settings("1:a", "secret")
        self.state = self.dp.fsm.get_context(self.bot, CHAT.id, USER.id)
        self.n = 0

    async def text(self, text: str):
        self.n += 1
        entities = (
            [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
            if text.startswith("/")
            else None
        )
        message = Message(
            message_id=self.n, date=datetime.datetime.now(), chat=CHAT,
            from_user=USER, text=text, entities=entities,
        )
        await self.dp.feed_update(self.bot, Update(update_id=self.n, message=message))

    async def button(self, data: str):
        self.n += 1
        message = Message(message_id=50, date=datetime.datetime.now(), chat=CHAT, text="menu")
        query = CallbackQuery(
            id=str(self.n), from_user=USER, chat_instance="c", message=message, data=data
        )
        await self.dp.feed_update(self.bot, Update(update_id=self.n, callback_query=query))


def run(coro_fn):
    async def go():
        h = Harness()
        await h.state.clear()
        await coro_fn(h)

    asyncio.run(go())


@pytest.mark.parametrize("command", ["/reset", "/help", "/stop"])
def test_a_command_at_the_key_prompt_is_not_saved_as_the_key(command):
    async def scenario(h):
        await h.state.set_state(ModelChange.update_api_key)
        await h.state.update_data(provider="acme")
        await h.text(command)
        assert not [c for c in h.backend.calls if c[0] == "update_provider"]
        assert await h.state.get_state() is None

    run(scenario)


def test_a_key_typed_at_the_key_prompt_is_saved():
    async def scenario(h):
        await h.state.set_state(ModelChange.update_api_key)
        await h.state.update_data(provider="acme")
        await h.text("sk-new")
        assert h.backend.calls == [("update_provider", "sk-new")]

    run(scenario)


def test_the_optional_custom_key_can_be_skipped():
    async def scenario(h):
        await h.state.set_state(ModelChange.custom_api_key)
        await h.state.update_data(
            custom_name="Local", custom_url="https://x.test/v1", custom_style="openai_compatible"
        )
        await h.button("skip_key")
        assert h.backend.calls == [("add_custom_provider", None)]
        assert await h.state.get_state() == ModelChange.model.state

    run(scenario)


def test_help_lists_the_commands_and_providers_answers():
    async def scenario(h):
        await h.text("/help")
        assert len(h.telegram.sent) == 1
        assert "/stop" in h.telegram.sent[0] and "Paypal" in h.telegram.sent[0]
        await h.text("/providers")
        assert h.telegram.sent[-1] == "إليك قائمة بمزودي الخدمة المتصلين بحسابك:"

    run(scenario)


@pytest.mark.parametrize("action", ["sync", "delete"])
def test_provider_sync_and_delete_buttons_reach_their_handler(action):
    async def scenario(h):
        await h.button(f"manage_provider:{action}:c1")
        assert h.backend.calls == [(f"{action}_provider", "c1")]

    run(scenario)


def test_the_provider_button_opens_its_menu():
    async def scenario(h):
        await h.button("manage_provider:c1")
        assert h.backend.calls == []
        assert h.telegram.sent[-1].startswith("إدارة الاتصال")

    run(scenario)
