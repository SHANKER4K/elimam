import asyncio
import logging
import time

from aiogram import Bot, F, Router
from aiogram.filters import Command
from aiogram.types import Message
from aiogram.utils.chat_action import ChatActionSender
from telegramify_markdown import convert, split_markdownv2

from app.backend import BackendClient, BackendError, BackendStreamError
from app.config import Settings


router = Router()
# Included before every other router, so a wizard step can't read "/stop" as an API key.
stop_router = Router()

# The reply being generated for each Telegram user, so /stop can cancel it.
# shortcut: lives in this process; needs shared storage if the bot ever runs as several.
_running: dict[int, asyncio.Task] = {}

logger = logging.getLogger(__name__)

# Telegram rate-limits edits; the status message changes at most this often.
STATUS_EVERY = 2.0


class _Status:
    """One progress message per answer, edited in place and deleted at the end.

    A failed update is only logged: progress is cosmetic, the answer is not.
    """

    def __init__(self, message: Message) -> None:
        self.message = message
        self.sent: Message | None = None
        self.labels: list[str] = []
        self.edited_at = 0.0

    async def show(self, label: str) -> None:
        self.labels.append(label)
        text = "🔎 جارٍ البحث في المصادر…\n\n" + "\n".join(
            f"• {item}" for item in self.labels[-5:]
        )
        try:
            if self.sent is None:
                self.sent = await self.message.answer(text, parse_mode=None)
            elif time.monotonic() - self.edited_at >= STATUS_EVERY:
                await self.sent.edit_text(text, parse_mode=None)
            else:
                return
            self.edited_at = time.monotonic()
        except Exception:
            logger.warning("status_update_failed", exc_info=True)

    async def close(self) -> None:
        sent, self.sent = self.sent, None
        if sent is None:
            return
        try:
            await sent.delete()
        except Exception:
            logger.warning("status_delete_failed", exc_info=True)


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
    status = _Status(message)

    async with ChatActionSender.typing(
        bot=bot,
        chat_id=message.chat.id,
    ):
        try:
            text_parts: list[str] = []

            async for kind, chunk in backend.stream_chat(
                path=settings.chat_path,
                message=message.text,
                telegram_id=str(user.id),
                username=user.username,
                display_name=user.first_name,
            ):
                if kind == "tool":
                    await status.show(chunk)
                else:
                    text_parts.append(chunk)

            await status.close()
            text = "".join(text_parts)

            if not text:
                await message.answer("لم أستطع توليد رد.")
                return

            # Split before rendering: cutting rendered MarkdownV2 can leave a
            # lone escape and Telegram rejects the piece.
            for chunk in split_markdownv2(*convert(text)):
                await message.answer(
                    chunk,
                    parse_mode="MarkdownV2",
                )

        except BackendStreamError as exc:
            await message.answer(f"تعذر إكمال الرد: {exc.detail}", parse_mode=None)

        except BackendError as exc:
            if " 409:" in str(exc):
                await message.answer(
                    "لا توجد جلسة نشطة. استخدم /start أو /model لاختيار نموذج أولاً."
                )
            elif exc.detail:
                await message.answer(f"تعذر إكمال الرد: {exc.detail}", parse_mode=None)
            else:
                await message.answer("حدث خطأ في الاتصال بالخادم، حاول مرة أخرى.")
                logger.error(exc)

        except Exception:
            logger.exception("Error while processing text message")
            await message.answer("حدث خطأ أثناء تجهيز الرد، حاول مرة أخرى.")

        finally:
            await status.close()
