import asyncio
import contextlib
import logging
import time

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command
from aiogram.types import Message
from aiogram.utils.chat_action import ChatActionSender
from telegramify_markdown import convert, split_markdownv2

from app.backend import BackendClient, BackendError
from app.config import Settings

router = Router()
# Included before every other router, so a wizard step can't read "/stop" as an API key.
stop_router = Router()

# The reply being generated for each Telegram user, so /stop can cancel it.
# shortcut: lives in this process; needs shared storage if the bot ever runs as several.
_running: dict[int, asyncio.Task] = {}

logger = logging.getLogger(__name__)

# Telegram limits edits of one message; a skipped step only delays the status.
STATUS_EVERY = 2.0

@stop_router.message(Command("stop"))
async def cmd_stop(message: Message) -> None:
    task = _running.get(message.from_user.id) if message.from_user else None
    if task is None:
        await message.answer("لا يوجد رد قيد التوليد.")
        return
    # Cancelling closes the backend stream, which stops the model run there.
    task.cancel()
    await message.answer("تم إيقاف الرد.")


@router.message(F.text)
async def handle_text(
    message: Message,
    bot: Bot,
    backend: BackendClient,
    settings: Settings,
) -> None:
    if not message.text or message.text.startswith("/"):
        return

    user = message.from_user
    if user is None:
        return

    # No await between this check and the insert, so two messages can't both pass.
    if user.id in _running:
        await message.answer("هناك رد قيد التوليد. انتظر حتى ينتهي أو أوقفه باستخدام /stop.")
        return

    task = asyncio.create_task(_reply(message, bot, backend, settings))
    _running[user.id] = task
    try:
        await task
    except asyncio.CancelledError:
        # /stop cancels only the reply; a cancel of this handler (shutdown) must go on.
        if asyncio.current_task().cancelling():
            raise
    finally:
        del _running[user.id]


async def _reply(message: Message, bot: Bot, backend: BackendClient, settings: Settings) -> None:
    user = message.from_user

    async with ChatActionSender.typing(
        bot=bot,
        chat_id=message.chat.id,
    ):
        # One message shows the current research step; it is deleted once done.
        status: Message | None = None
        steps = 0
        shown_at = 0.0
        try:
            text_parts: list[str] = []

            async for kind, chunk in backend.stream_chat(
                path=settings.chat_path,
                message=message.text,
                telegram_id=str(user.id),
                username=user.username,
                display_name=user.first_name,
            ):
                if kind == "text":
                    text_parts.append(chunk)
                    continue
                steps += 1
                if status is not None and time.monotonic() - shown_at < STATUS_EVERY:
                    continue
                label = f"{chunk} ({steps})"
                try:
                    if status is None:
                        status = await message.answer(label, parse_mode=None)
                    else:
                        await status.edit_text(label, parse_mode=None)
                    shown_at = time.monotonic()
                except TelegramAPIError:
                    # A lost status line must never cost the answer.
                    logger.warning("status update failed", exc_info=True)

            text = "".join(text_parts)

            if not text:
                await message.answer("لم أستطع توليد رد.")
                return

            # Split the rendered text, not the Markdown source: cutting MarkdownV2
            # can leave half an escape or an unclosed mark, which Telegram rejects.
            for chunk in split_markdownv2(*convert(text)):
                await message.answer(
                    chunk,
                    parse_mode="MarkdownV2",
                )

        except BackendError as exc:
            if exc.detail:
                await message.answer(exc.detail, parse_mode=None)
            elif " 409:" in str(exc):
                await message.answer(
                    "لا توجد جلسة نشطة. استخدم /start أو /model لاختيار نموذج أولاً."
                )
            else:
                await message.answer("حدث خطأ في الاتصال بالخادم، حاول مرة أخرى.")
                logger.error(exc)

        except Exception:
            logger.exception("Error while processing text message")
            await message.answer("حدث خطأ أثناء تجهيز الرد، حاول مرة أخرى.")

        finally:
            if status is not None:
                with contextlib.suppress(TelegramAPIError):
                    await status.delete()
