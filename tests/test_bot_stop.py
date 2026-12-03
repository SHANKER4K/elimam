"""/stop cancels the caller's running reply and closes the backend stream."""

import asyncio
import pathlib
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("aiogram")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "telegram_bot"))

from app.handlers import chat  # noqa: E402


def _message(text: str):
    return SimpleNamespace(
        text=text,
        chat=SimpleNamespace(id=1),
        from_user=SimpleNamespace(id=7, username="u", first_name="U"),
        answer=AsyncMock(),
    )


def test_stop_closes_the_stream_and_frees_the_user():
    closed = []

    async def endless(**_kwargs):
        try:
            while True:
                yield "text", "word "
                await asyncio.sleep(0.01)
        finally:
            closed.append(True)

    backend = SimpleNamespace(stream_chat=endless)
    settings = SimpleNamespace(chat_path="/chat")

    async def main():
        first, second, stop = _message("q"), _message("q2"), _message("/stop")
        running = asyncio.create_task(chat.handle_text(first, AsyncMock(), backend, settings))
        await asyncio.sleep(0.05)
        await chat.handle_text(second, AsyncMock(), backend, settings)
        assert "/stop" in second.answer.await_args.args[0]
        await chat.cmd_stop(stop)
        await asyncio.wait_for(running, 1)
        assert closed == [True]
        assert not chat._running
        first.answer.assert_not_awaited()
        stop.answer.assert_awaited_once()

    asyncio.run(main())


def test_cancelling_the_handler_itself_is_not_swallowed():
    async def endless(**_kwargs):
        await asyncio.sleep(3600)
        yield "text", ""

    async def main():
        running = asyncio.create_task(
            chat.handle_text(
                _message("q"),
                AsyncMock(),
                SimpleNamespace(stream_chat=endless),
                SimpleNamespace(chat_path="/chat"),
            )
        )
        await asyncio.sleep(0.05)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert not chat._running

    asyncio.run(main())
