import logging

from aiogram import Router
from aiogram.filters.command import Command
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, Message
from app.backend import BackendClient, BackendError
from telegramify_markdown import markdownify

router = Router()

logger = logging.getLogger(__name__)


HELP_TEXT = """> الأوامر

- /start: بدء المحادثة وإعداد الحساب
- /model: اختيار النموذج وتغيير إعداداته
- /providers: إدارة مزودي الخدمة المتصلين بحسابك
- /reset: بدء محادثة جديدة
- /stop: إيقاف الرد الحالي
- /help: هذه القائمة

> Help me continue on this project

**Paypal:** `medjahdiismail1998@gmail.com`

**Binance:** `582355344`
• BSC: `0x95f983d483c9aec9ffc198491fff598317abe8e8`
• TRX: `TEfeRsKniPqWqjNgi3mZEzkjysmoHoBthm`
• ETH: `0x95f983d483c9aec9ffc198491fff598317abe8e8`
• TON: `UQDezY2u0Ujg3nbckKy_1JX71c2CB4zP_7oiMlyQcwzPv2m-`


**RedotPay:** `199250977`
• BSC: `0x76e4668FaBaf27Ad69bEa1De71e73C09391Ace2E`
• TRX: `TSWmeYgCwEYHgbHtZmvome6Q9HvdcPTWSS`
• ETH: `0x76e4668FaBaf27Ad69bEa1De71e73C09391Ace2E`
"""


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    await message.answer(markdownify(HELP_TEXT), parse_mode="MarkdownV2")


@router.message(Command("providers"))
async def cmd_providers(
    message: Message, backend: BackendClient
) -> None:
    telegram_id = str(message.from_user.id)
    try:
        result = await backend.list_my_providers(telegram_id)
        connections = result.get("connections", [])
    except BackendError:
        await message.answer("تعذر جلب قائمة المزودين. حاول مرة أخرى.")
        return

    if not connections:
        await message.answer("لا تملك أي اتصالات حالية بمزودي خدمة.")
        return

    keyboard = InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=c["name"], callback_data=f"manage_provider:{c['id']}")]
            for c in connections
        ]
    )
    await message.answer("إليك قائمة بمزودي الخدمة المتصلين بحسابك:", reply_markup=keyboard)
