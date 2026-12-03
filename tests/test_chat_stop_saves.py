"""/stop closes the stream, which cancels the run: the partial turn must still be saved."""

import asyncio
import time

import anyio
from pydantic_ai import Agent
from pydantic_ai.models.function import FunctionModel

from tests.chat_harness import chat


def test_cancelled_turn_is_still_saved(monkeypatch):
    async def endless(messages, info):
        while True:
            yield "word "
            await asyncio.sleep(0.01)

    saved = []

    def persist(_sid, _all_msgs, new_msgs, _digest):
        time.sleep(0.05)
        saved.append(new_msgs)

    monkeypatch.setattr(chat, "_build_agent", lambda **_: Agent(FunctionModel(stream_function=endless)))
    monkeypatch.setattr(chat, "load_session_state", lambda _sid: ([], None))
    monkeypatch.setattr(chat, "persist_turn", persist)

    async def consume():
        async for _ in chat.stream(
            "q", session_id="s", provider_slug="openai", provider_url="",
            api_key="k", model_name="m", variant="none",
        ):
            pass

    async def main():
        # The same level-triggered cancel Starlette uses when the client hangs up.
        async with anyio.create_task_group() as tg:
            tg.start_soon(consume)
            await anyio.sleep(0.2)
            tg.cancel_scope.cancel()

    for _ in range(5):
        saved.clear()
        asyncio.run(main())
        assert saved, "the cancelled turn was not saved"
