import concurrent.futures
import json
import shutil
import sys
import urllib.parse
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PILOT, connect

BASE = "https://huggingface.co/datasets/AuthenticIlm/Shamela4_Full_DB/resolve/main/"


def fetch_file(book_id: int, directory: str, name: str, expected_size: int | None = None) -> tuple[int, str, str]:
    out = PILOT / str(book_id) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and (expected_size is None or out.stat().st_size == expected_size):
        return book_id, name, f"cached ({out.stat().st_size} B)"

    # Reuse local samples from the earlier investigation if present.
    cached = Path("/tmp/opencode/shamela/booksample") / str(book_id) / name
    if cached.exists() and (expected_size is None or cached.stat().st_size == expected_size):
        shutil.copy2(cached, out)
        return book_id, name, f"copied ({out.stat().st_size} B)"

    url = BASE + urllib.parse.quote(directory) + "/" + name
    last_err = None
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=180) as r:
                r.raise_for_status()
                tmp = out.with_suffix(out.suffix + ".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1024 * 256):
                        if chunk:
                            f.write(chunk)
                tmp.replace(out)
            size = out.stat().st_size
            if expected_size is not None and size != expected_size:
                last_err = RuntimeError(f"size mismatch {size} != {expected_size}")
                continue
            return book_id, name, f"downloaded ({size} B)"
        except Exception as e:  # noqa: BLE001
            last_err = e
    return book_id, name, f"FAILED: {last_err}"


def main() -> None:
    conn = connect()
    rows = conn.execute(
        "SELECT book_id, directory, pages_bytes FROM books WHERE is_pilot=1 ORDER BY book_id"
    ).fetchall()
    jobs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        # metadata first (small), then pages/toc using manifest sizes if available
        for r in rows:
            for name in ("manifest.json", "book_metadata.json", "toc.jsonl"):
                jobs.append(ex.submit(fetch_file, r["book_id"], r["directory"], name, None))
        for j in concurrent.futures.as_completed(jobs):
            bid, name, status = j.result()
            print(f"{bid:>5} {name:<20} {status}")

        jobs2 = []
        for r in rows:
            mp = PILOT / str(r["book_id"]) / "manifest.json"
            expected = r["pages_bytes"]
            if mp.exists():
                m = json.loads(mp.read_text(encoding="utf-8"))
                expected = next((f["bytes"] for f in m.get("files", []) if f["path"] == "pages.jsonl"), expected)
            jobs2.append(ex.submit(fetch_file, r["book_id"], r["directory"], "pages.jsonl", expected))
        for j in concurrent.futures.as_completed(jobs2):
            bid, name, status = j.result()
            print(f"{bid:>5} {name:<20} {status}")
    conn.close()


if __name__ == "__main__":
    main()
