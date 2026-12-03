"""#59: get_conn can wait up to 30 s for a free connection. Inside an `async def`
route that wait would freeze the whole event loop, so such routes must be plain
`def` (FastAPI runs those in its threadpool) or use asyncio.to_thread.

Parsed with `ast`, not imported: importing api/* needs the database.
"""

import ast
import pathlib

API = pathlib.Path(__file__).resolve().parents[1] / "api"


def _direct_calls(func: ast.AsyncFunctionDef) -> set[str]:
    """Names called in this body, not counting nested functions or to_thread targets."""
    names: set[str] = set()
    stack = list(func.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            names.add(node.func.id)
        stack.extend(ast.iter_child_nodes(node))
    return names


def test_async_routes_do_not_query_the_database_on_the_event_loop():
    offenders = []
    for path in sorted(API.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.AsyncFunctionDef) and "get_conn" in _direct_calls(node):
                offenders.append(f"{path.name}:{node.lineno} {node.name}")
    assert not offenders, offenders
