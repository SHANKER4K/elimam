"""Human-readable presentation for the tool events the UI renders.

The SSE layer streams raw tool names and raw results. Without this module a
client has to know every tool name, every argument shape and every payload
shape to show a step — which is why the Telegram bot printed
`🔎 search:` and nothing else. Each tool gets a label, an Arabic subtitle built
from its arguments, and a one-line summary of its result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

COLLECTION_LABELS = {
    "quran": "القرآن",
    "hadith": "الحديث",
    "athar": "الآثار",
    "tafsir": "التفسير",
    "hadith_studies": "علوم الحديث",
    "books": "الكتب",
}

PREVIEW_ROWS = 3
PREVIEW_CHARS = 160


def _no_args(args: dict) -> str:
    return ""


def _quran_subtitle(args: dict) -> str:
    """get_quran arrives as {"req": {"ids": ...}}."""
    req = args.get("req")
    if isinstance(req, dict):
        return str(req.get("ids") or "")
    return ""


def _search_subtitle(args: dict) -> str:
    collection = COLLECTION_LABELS.get(args.get("collection", ""), "")
    query = str(args.get("query_text") or "")
    filters = args.get("filters") or {}

    detail = ""
    if isinstance(filters, dict) and filters:
        detail = " · ".join(f"{k}={v}" for k, v in filters.items())

    parts = [p for p in (collection, query, detail) if p]
    return " · ".join(parts)


def _find_subtitle(args: dict) -> str:
    return str(args.get("name") or "")


def _chunk_subtitle(args: dict) -> str:
    collection = COLLECTION_LABELS.get(args.get("collection", ""), "")
    ids = str(args.get("ids") or "")
    return " · ".join(p for p in (collection, ids) if p)


def _isnad_summary(result: Any) -> str:
    if isinstance(result, dict) and "other_ways" in result:  # read from its text
        ways = result["chains"] + [c for w in result["other_ways"] for c in w["chains"]]
        return f"{len(ways)} طريقًا"
    if isinstance(result, dict) and "chains_known" in result:
        return f"{result['chains_known']} طريقًا"
    return "الأسانيد"


def _count_summary(result: Any) -> str:
    if isinstance(result, list):
        return f"{len(result)} نتيجة"
    if isinstance(result, dict):
        return "مقتطف واحد"
    return "تم"


def _is_error(result: Any) -> bool:
    return (
        isinstance(result, list)
        and len(result) == 1
        and isinstance(result[0], dict)
        and "error" in result[0]
    )


def _preview(result: Any) -> list[dict]:
    """At most PREVIEW_ROWS short rows — the UI's card, not the model's context."""
    if isinstance(result, list):
        rows = [row for row in result if isinstance(row, dict)][:PREVIEW_ROWS]
        return [
            {
                "ids": row.get("ids"),
                "text": str(row.get("preview") or row.get("text") or "")[
                    :PREVIEW_CHARS
                ],
            }
            for row in rows
        ]
    if isinstance(result, dict):
        return [
            {
                "ids": result.get("ids") or result.get("chunk_id"),
                "text": str(result.get("text") or "")[:PREVIEW_CHARS],
            }
        ]
    return []


@dataclass(frozen=True)
class ToolPresenter:
    label: str
    icon: str
    subtitle: Callable[[dict], str] = _no_args
    summary: Callable[[Any], str] = _count_summary


PRESENTERS: dict[str, ToolPresenter] = {
    "search": ToolPresenter("بحث في المصادر", "search", _search_subtitle),
    "get_quran": ToolPresenter("آية قرآنية", "quran", _quran_subtitle),
    "get_isnad": ToolPresenter(
        "أسانيد الرواية", "hadith", lambda a: str(a.get("ids") or ""), _isnad_summary
    ),
    "get_chunk": ToolPresenter("قراءة مقتطف", "book", _chunk_subtitle),
    "find_book": ToolPresenter("مطابقة اسم كتاب", "list", _find_subtitle),
    "find_category": ToolPresenter("مطابقة تصنيف", "list", _find_subtitle),
}


def presenter(tool_name: str) -> ToolPresenter:
    # Unknown tool: still render something instead of breaking the stream.
    return PRESENTERS.get(tool_name) or ToolPresenter(tool_name, "tool")


def describe_call(tool_name: str, args: dict) -> dict:
    p = presenter(tool_name)
    return {"title": p.label, "icon": p.icon, "subtitle": p.subtitle(args)}


def describe_result(tool_name: str, result: Any, duration_ms: int | None) -> dict:
    p = presenter(tool_name)

    if _is_error(result):
        return {
            "title": p.label,
            "icon": p.icon,
            "status": "error",
            "message": result[0]["error"],
            "duration_ms": duration_ms,
            "preview": [],
        }

    count = len(result) if isinstance(result, list) else None

    return {
        "title": p.label,
        "icon": p.icon,
        "status": "empty" if count == 0 else "ok",
        "count": count,
        "summary": p.summary(result),
        "duration_ms": duration_ms,
        "preview": _preview(result),
    }
