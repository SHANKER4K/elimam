from __future__ import annotations

import logging

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message, InlineKeyboardButton, InlineKeyboardMarkup

from app.backend import BackendClient, BackendError
from app.config import Settings
from app.states import ModelChange

router = Router()
logger = logging.getLogger(__name__)

RETRY = "حاول مرة أخرى."


def providers_keyboard(providers: dict) -> InlineKeyboardMarkup:
    buttons = [
        [InlineKeyboardButton(text=name, callback_data=f"provider:{name}")]
        for name in providers
    ]
    buttons.append([InlineKeyboardButton(text="➕ إضافة مزود مخصص", callback_data="provider:custom")])
    return InlineKeyboardMarkup(inline_keyboard=buttons)


def models_keyboard(providers: dict, provider: str) -> InlineKeyboardMarkup:
    models = providers.get(provider, {}).get("models", {})
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=model, callback_data=f"model:{model}")] for model in models
        ]
    )


def variants_keyboard(providers: dict, provider: str, model: str) -> InlineKeyboardMarkup:
    variants = providers.get(provider, {}).get("models", {}).get(model, {}).get("variants") or (
        "low",
        "high",
        "max",
    )
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text=variant.title(), callback_data=f"variant:{variant}")
                for variant in variants
            ]
        ]
    )


async def _load_providers_or_notify(
    backend: BackendClient, settings: Settings, message: Message, state: FSMContext
) -> dict | None:
    try:
        providers = await backend.fetch_providers(settings.providers_path)
    except BackendError:
        await message.answer("تعذر جلب قائمة مزودي الخدمة من الخادم. حاول مرة أخرى.")
        return None
    if providers:
        await state.update_data(providers=providers)
    return providers


@router.message(Command("model"))
async def cmd_model(
    message: Message, state: FSMContext, backend: BackendClient, settings: Settings
) -> None:
    user = message.from_user
    if user is None:
        return
    telegram_id = str(user.id)

    try:
        existing = await backend.find_user(telegram_id, settings.user_lookup_path)
    except BackendError:
        await message.answer("فشل الاتصال بالخادم. حاول مرة أخرى.")
        return

    if not existing:
        await message.answer("لم يتم العثور على حساب. استخدم الأمر /start أولاً.")
        return

    providers = await _load_providers_or_notify(backend, settings, message, state)
    if providers is None:
        return

    if not providers:
        await message.answer("لا يوجد مزودو خدمة مهيأون حاليًا.")
        return

    await state.clear()
    await state.update_data(user_id=existing["id"], providers=providers)
    await state.set_state(ModelChange.provider)
    await message.answer("اختر مزود الخدمة:", reply_markup=providers_keyboard(providers))


@router.callback_query(ModelChange.provider, F.data.startswith("provider:"))
async def model_choose_provider(
    callback: CallbackQuery, state: FSMContext, backend: BackendClient, settings: Settings
) -> None:
    provider = callback.data.split(":", 1)[1]
    data = await state.get_data()
    user_id = data["user_id"]
    providers = data.get("providers", {})

    if provider == "custom":
        await state.set_state(ModelChange.custom_name)
        await callback.message.edit_text("أدخل اسمًا مخصصًا لمزود الخدمة:")
        await callback.answer()
        return

    if not providers or provider not in providers:
        await callback.answer("مزود خدمة غير صالح.", show_alert=True)
        return

    await state.update_data(provider=provider)

    try:
        has_key = await backend.key_exists(
            path_template=settings.key_exists_path,
            user_id=user_id,
            provider=provider,
            telegram_id=str(callback.from_user.id),
        )
    except BackendError:
        await callback.message.answer("تعذر التحقق من مفتاح API. حاول مرة أخرى.")
        await callback.answer()
        return
    # if the provider is "free" the user should go to models to choose a model
    if provider == "free":
        await state.set_state(ModelChange.model)
        await callback.message.edit_text(
            f"مزود الخدمة: {provider}\n\nهذا المزود لا يتطلب مفتاح API. اختر نموذجًا:",
            reply_markup=models_keyboard(providers, provider),
        )
        await callback.answer()
        return

    if has_key:
        await state.set_state(ModelChange.model)
        await callback.message.edit_text(
            f"مزود الخدمة: {provider}\n\nلديك مفتاح API مسجل بالفعل. هل تريد تحديثه؟",
            reply_markup=InlineKeyboardMarkup(
                inline_keyboard=[
                    [InlineKeyboardButton(text="تحديث المفتاح", callback_data="update_key")],
                    [InlineKeyboardButton(text="تجاوز والذهاب للنماذج", callback_data="proceed_to_models")],
                ]
            )
        )
    else:
        await state.set_state(ModelChange.api_key)
        await callback.message.edit_text(f"""المزود المختار: {provider}

اضف الAPI key الخاص بك

لا تملك واحدا؟
سجل في هذه المنصات و خذ واحدا مجّانيّا
- https://opencode.ai/auth
- https://inference.dahl.global/#api-key
- https://portal.nousrese""")

    await callback.answer()


@router.message(ModelChange.api_key, F.text)
async def model_receive_api_key(
    message: Message, state: FSMContext, backend: BackendClient
) -> None:
    """First key for a builtin provider: connect it, which stores the key and
    seeds/discovers its models in the same call."""
    api_key = message.text.strip()
    if not api_key:
        await message.answer("أرسل مفتاح API صالحًا.")
        return

    data = await state.get_data()
    provider = data.get("provider")
    providers = data.get("providers", {})
    telegram_id = str(message.from_user.id)

    if not provider:
        await state.clear()
        await message.answer("انتهت صلاحية العملية. استخدم الأمر /model مجددًا.")
        return

    try:
        await message.delete()
    except Exception:
        pass

    try:
        provider_id = await backend.catalog_provider_id(telegram_id, provider)
        if provider_id is None:
            raise BackendError("unknown provider", f"مزود خدمة غير معروف: {provider}")
        connection = await backend.connect_provider(
            telegram_id, provider_id, api_key=api_key
        )
    except BackendError as exc:
        logger.warning("connect provider failed: %s", exc)
        await message.answer(f"تعذر حفظ مفتاح API: {exc.detail or RETRY}")
        return

    # Pinned on the session so a custom connection (no catalog slug) resolves.
    await state.update_data(user_provider_id=connection["id"])
    await state.set_state(ModelChange.model)
    await message.answer(
        f"مزود الخدمة: {provider}\n\nاختر نموذجًا:",
        reply_markup=models_keyboard(providers, provider),
    )


@router.callback_query(ModelChange.model, F.data == "update_key")
async def model_request_key_update(callback: CallbackQuery, state: FSMContext) -> None:
    await state.set_state(ModelChange.update_api_key)
    await callback.message.edit_text("أدخل مفتاح API الجديد:")
    await callback.answer()


@router.callback_query(ModelChange.model, F.data == "proceed_to_models")
async def model_proceed_to_models(
    callback: CallbackQuery, state: FSMContext, backend: BackendClient
) -> None:
    data = await state.get_data()
    providers = data.get("providers", {})
    provider = data.get("provider")

    try:
        connection = await backend.connection_for_provider(
            str(callback.from_user.id), provider
        )
    except BackendError:
        connection = None
    if connection:
        # Builtin providers also resolve by slug; a custom one needs this id.
        await state.update_data(user_provider_id=connection["id"])

    await callback.message.edit_text(f"مزود الخدمة: {provider}\n\nاختر نموذجًا:")
    await callback.message.answer(
        "اختر نموذجًا:", reply_markup=models_keyboard(providers, provider)
    )
    await callback.answer()


@router.message(ModelChange.custom_name, F.text)
async def model_custom_name(
    message: Message, state: FSMContext
) -> None:
    name = message.text.strip()
    if not name:
        await message.answer("أرسل اسمًا صالحًا.")
        return

    await state.update_data(custom_name=name)
    await state.set_state(ModelChange.custom_url)
    await message.answer("أدخل عنوان URL لمزود الخدمة المخصص:")

@router.message(ModelChange.custom_url, F.text)
async def model_custom_url(
    message: Message, state: FSMContext
) -> None:
    url = message.text.strip()
    if not url:
        await message.answer("أرسل عنوان URL صالحًا.")
        return

    await state.update_data(custom_url=url)
    await state.set_state(ModelChange.custom_style)
    await message.answer(
        "اختر نمط واجهة API:",
        reply_markup=InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text="OpenAI-compatible",
                        callback_data="api_style:openai_compatible"
                    ),
                    InlineKeyboardButton(
                        text="Anthropic-compatible",
                        callback_data="api_style:anthropic_compatible"
                    )
                ]
            ]
        )
    )

@router.callback_query(ModelChange.custom_style, F.data.startswith("api_style:"))
async def model_custom_style(
    callback: CallbackQuery, state: FSMContext
) -> None:
    api_style = callback.data.split(":", 1)[1]
    await state.update_data(custom_style=api_style)
    await state.set_state(ModelChange.custom_api_key)
    await callback.message.edit_text(
        "أدخل مفتاح API، أو تخطَّ إن كان المزود لا يحتاج مفتاحًا:",
        reply_markup=InlineKeyboardMarkup(
            inline_keyboard=[[InlineKeyboardButton(text="تخطي", callback_data="skip_key")]]
        ),
    )
    await callback.answer()

@router.message(ModelChange.custom_api_key, F.text)
async def model_custom_api_key(
    message: Message, state: FSMContext, backend: BackendClient
) -> None:
    try:
        await message.delete()
    except Exception:
        pass
    await _add_custom_provider(
        message, str(message.from_user.id), state, backend, message.text.strip()
    )


@router.callback_query(ModelChange.custom_api_key, F.data == "skip_key")
async def model_custom_skip_key(
    callback: CallbackQuery, state: FSMContext, backend: BackendClient
) -> None:
    await callback.answer()
    await callback.message.edit_reply_markup(reply_markup=None)
    await _add_custom_provider(callback.message, str(callback.from_user.id), state, backend, "")


async def _add_custom_provider(
    message: Message, telegram_id: str, state: FSMContext, backend: BackendClient, api_key: str
) -> None:
    data = await state.get_data()
    name = data.get("custom_name")
    url = data.get("custom_url")
    api_style = data.get("custom_style")

    if not name or not url or not api_style:
        await state.clear()
        await message.answer("انتهت جلسة الإعداد. استخدم الأمر /model مجددًا.")
        return

    try:
        connection = await backend.add_custom_provider(
            telegram_id=telegram_id,
            name=name,
            base_url=url,
            api_style=api_style,
            api_key=api_key or None,
        )
    except BackendError as exc:
        logger.warning("add custom provider failed: %s", exc)
        await message.answer(f"تعذر إضافة مزود مخصص: {exc.detail or RETRY}")
        return

    # The wizard validates models and variants against the state's catalog, so a
    # custom connection has to be injected under its own name: it has no slug.
    custom_name = connection.get("name") or name
    custom_models = {
        model["modelId"]: {"variants": model["variants"]}
        for model in (connection.get("models") or [])
        if model.get("enabled")
    }
    await state.update_data(
        providers={**data.get("providers", {}), custom_name: {"models": custom_models}},
        provider=custom_name,
        user_provider_id=connection["id"],
    )

    if not custom_models:
        await message.answer(
            f"تم إضافة مزود الخدمة: {custom_name}\n\n"
            "لم يُعثر على أي نموذج على هذا العنوان. تأكد من صحة العنوان أو أضف النموذج يدويًا من الويب."
        )
        return

    await state.set_state(ModelChange.model)
    await message.answer(
        f"تم إضافة مزود مخصص بنجاح: {custom_name}\n\n"
        f"عنوان: {url}\n"
        f"نمط واجهة: {api_style}\n\n"
        "اختر نموذجًا من القائمة التالية:",
        reply_markup=models_keyboard({custom_name: {"models": custom_models}}, custom_name),
    )

@router.message(ModelChange.update_api_key, F.text)
async def model_update_api_key(
    message: Message, state: FSMContext, backend: BackendClient
) -> None:
    api_key = message.text.strip()
    if not api_key:
        await message.answer("أرسل مفتاح API صالحًا.")
        return

    data = await state.get_data()
    provider = data.get("provider")
    telegram_id = str(message.from_user.id)

    if not provider:
        await state.clear()
        await message.answer("انتهت جلسة التحديث. استخدم الأمر /model مجددًا.")
        return

    try:
        await message.delete()
    except Exception:
        pass

    try:
        connection = await backend.connection_for_provider(telegram_id, provider)
        if not connection:
            raise BackendError("no connection", "لم يتم العثور على اتصال لهذا المزود.")

        await backend.update_provider(
            telegram_id=telegram_id,
            connection_id=connection["id"],
            body={"api_key": api_key},
        )
    except BackendError as exc:
        logger.warning("update key failed: %s", exc)
        await message.answer(f"تعذر تحديث مفتاح API: {exc.detail or RETRY}")
        return

    await state.clear()
    await message.answer(
        f"تم تحديث مفتاح API لمزود الخدمة: {provider} بنجاح.\n\n"
        "يمكنك الآن العودة واختيار النموذج.",
    )


@router.callback_query(ModelChange.model, F.data.startswith("model:"))
async def model_choose_model(callback: CallbackQuery, state: FSMContext) -> None:
    model = callback.data.split(":", 1)[1]
    data = await state.get_data()
    provider = data.get("provider")
    providers = data.get("providers", {})

    if not provider or model not in providers.get(provider, {}).get("models", {}):
        await callback.answer("نموذج غير صالح.", show_alert=True)
        return

    await state.update_data(model=model)
    await state.set_state(ModelChange.variant)
    await callback.message.edit_text(
        f"مزود الخدمة: {provider}\nالنموذج: {model}\n\nاختر مستوى التفكير:"
    )
    await callback.message.answer(
        "اختر درجة التفكير للنموذج:", reply_markup=variants_keyboard(providers, provider, model)
    )
    await callback.answer()


@router.callback_query(ModelChange.variant, F.data.startswith("variant:"))
async def model_choose_variant(
    callback: CallbackQuery, state: FSMContext, backend: BackendClient, settings: Settings
) -> None:
    variant = callback.data.split(":", 1)[1]
    telegram_id = str(callback.from_user.id)
    data = await state.get_data()
    user_id = data["user_id"]
    provider = data.get("provider")
    model = data.get("model")
    providers = data.get("providers", {})

    valid_variants = providers.get(provider, {}).get("models", {}).get(model, {}).get(
        "variants"
    ) or ("low", "high", "max")
    if not user_id or not provider or not model or variant not in valid_variants:
        await state.clear()
        await callback.message.answer(
            "انتهت صلاحية العملية أو البيانات غير صالحة. استخدم الأمر /model مجددًا."
        )
        await callback.answer()
        return

    try:
        session = await backend.get_active_session(
            path_template=settings.active_session_path,
            user_id=user_id,
            telegram_id=telegram_id,
        )
        if session is None:
            await backend.create_session(
                path=settings.session_create_path,
                user_id=user_id,
                telegram_id=telegram_id,
                model_provider=provider,
                model_name=model,
                model_variant=variant,
                user_provider_id=data.get("user_provider_id"),
            )
        else:
            await backend.update_session_model(
                path_template=settings.session_model_update_path,
                session_id=session["id"],
                telegram_id=telegram_id,
                model_provider=provider,
                model_name=model,
                model_variant=variant,
                user_provider_id=data.get("user_provider_id"),
            )
    except BackendError:
        await callback.message.answer("تعذر تحديث النموذج. حاول مرة أخرى.")
        await callback.answer()
        return

    await state.clear()
    await callback.message.edit_text(
        f"تم تحديث النموذج.\n\nمزود الخدمة: {provider}\nالنموذج: {model}\nالإضافة: {variant}"
    )
    await callback.answer()

# Only "manage_provider:<id>": the sync and delete buttons share the prefix.
@router.callback_query(F.data.regexp(r"^manage_provider:[^:]+$"))
async def manage_provider_menu(
    callback: CallbackQuery, backend: BackendClient
) -> None:
    cid = callback.data.split(":", 1)[1]
    
    keyboard = InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="🔄 مزامنة النماذج", callback_data=f"manage_provider:sync:{cid}")],
            [InlineKeyboardButton(text="🗑️ حذف الاتصال", callback_data=f"manage_provider:delete:{cid}")],
            [InlineKeyboardButton(text="⬅️ عودة", callback_data="back_to_providers")],
        ]
    )
    
    await callback.message.edit_text(
        "إدارة الاتصال بمزود الخدمة:\n\nاختر إجراءً:",
        reply_markup=keyboard
    )
    await callback.answer()

@router.callback_query(F.data.startswith("manage_provider:sync:"))
async def manage_provider_sync(
    callback: CallbackQuery, backend: BackendClient
) -> None:
    cid = callback.data.split(":", 2)[2]
    try:
        await backend.sync_provider(str(callback.from_user.id), cid)
        await callback.answer("تمت مزامنة النماذج بنجاح ✅", show_alert=True)
    except BackendError as exc:
        logger.warning("sync provider failed: %s", exc)
        # An alert holds at most 200 characters.
        await callback.answer(f"فشلت المزامنة: {exc.detail or RETRY}"[:200], show_alert=True)

@router.callback_query(F.data.startswith("manage_provider:delete:"))
async def manage_provider_delete(
    callback: CallbackQuery, backend: BackendClient
) -> None:
    cid = callback.data.split(":", 2)[2]
    try:
        await backend.delete_provider(str(callback.from_user.id), cid)
        await callback.message.edit_text("تم حذف الاتصال بنجاح. يمكنك إضافة مزود جديد باستخدام /model.")
        await callback.answer()
    except BackendError as exc:
        logger.warning("delete provider failed: %s", exc)
        await callback.answer(f"فشل الحذف: {exc.detail or RETRY}"[:200], show_alert=True)

@router.callback_query(F.data == "back_to_providers")
async def manage_provider_back(
    callback: CallbackQuery, backend: BackendClient
) -> None:
    telegram_id = str(callback.from_user.id)
    try:
        result = await backend.list_my_providers(telegram_id)
        connections = result.get("connections", [])
    except BackendError:
        await callback.answer("تعذر جلب القائمة.", show_alert=True)
        return

    keyboard = InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=c["name"], callback_data=f"manage_provider:{c['id']}")]
            for c in connections
        ]
    )
    await callback.message.edit_text("إليك قائمة بمزودي الخدمة المتصلين بحسابك:", reply_markup=keyboard)
    await callback.answer()
