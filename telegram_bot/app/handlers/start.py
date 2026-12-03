from __future__ import annotations

from aiogram import Router
from aiogram.filters import Command, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.types import Message

from app.backend import BackendClient, BackendError
from app.config import Settings
from app.handlers.model import cmd_model

router = Router()


@router.message(Command("start"), StateFilter("*"))
async def cmd_start(
    message: Message, state: FSMContext, backend: BackendClient, settings: Settings
) -> None:
    await state.clear()

    user = message.from_user
    if user is None:
        return
    telegram_id = str(user.id)

    try:
        # Any bot request already creates the user, with no names; this upsert adds
        # them. So "does the user exist" cannot tell a new user: the session can.
        account = await backend.create_user(
            path=settings.user_create_path,
            username=user.username,
            display_name=user.full_name,
            telegram_id=telegram_id,
        )
        session = await backend.get_active_session(
            path_template=settings.active_session_path,
            user_id=account["id"],
            telegram_id=telegram_id,
        )
    except BackendError:
        await message.answer("فشل الاتصال بالخادم. حاول مرة أخرى.")
        return

    if session is not None:
        await message.answer(
            f"مرحبا بك مجددا، {user.first_name}! اكتب ما تريد السؤال أو البحث عنه.\n\n"
            "يمكنك بدء محادثة جديدة باستخدام /reset أو تغيير النموذج باستخدام /model"
        )
        return

    await message.answer(f"مرحبًا {user.first_name}! لنبدأ باختيار النموذج الذي ستعمل به.")
    await cmd_model(message, state, backend, settings)
