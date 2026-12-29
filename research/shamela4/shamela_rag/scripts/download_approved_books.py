"""Download pages/toc/manifest for approved books in selected collections."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.parse
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, connect  # noqa: E402

BASE = "https://huggingface.co/datasets/AuthenticIlm/Shamela4_Full_DB/resolve/main/"
OUT = DATA / "approved_books"


def fetch(book_id: int, directory: str, name: str, expected: int | None) -> tuple[int, str, str]:
    out = OUT / str(book_id) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and (expected is None or out.stat().st_size == expected):
        return book_id, name, "cached"
    pilot = DATA / "pilot" / str(book_id) / name
    if pilot.exists() and (expected is None or pilot.stat().st_size == expected):
        import shutil
        shutil.copy2(pilot, out)
        return book_id, name, "copied_pilot"
    url = BASE + urllib.parse.quote(directory) + "/" + name
    last = None
    headers = {}
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    for attempt in range(5):
        try:
            with requests.get(url, stream=True, timeout=180, headers=headers) as r:
                if r.status_code == 429:
                    wait = int(r.headers.get("Retry-After", "10") or "10")
                    last = f"429 retry after {wait}s"
                    time.sleep(min(wait, 120) + attempt * 2)
                    continue
                r.raise_for_status()
                tmp = out.with_suffix(out.suffix + ".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1024 * 256):
                        if chunk:
                            f.write(chunk)
                tmp.replace(out)
            size = out.stat().st_size
            if expected is not None and size != expected:
                last = f"size {size} != {expected}"
                continue
            return book_id, name, f"ok {size}"
        except Exception as e:  # noqa: BLE001
            last = str(e)
    return book_id, name, f"FAILED {last}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collections", default="hadith,athar")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    colls = [x.strip() for x in args.collections.split(",") if x.strip()]
    conn = connect()
    rows = conn.execute(
        f"""SELECT ab.book_id, b.directory, b.pages_bytes, b.toc_count FROM approved_books ab JOIN books b ON b.book_id=ab.book_id
            WHERE ab.collection IN ({','.join('?'*len(colls))}) ORDER BY ab.book_id""",
        colls,
    ).fetchall()
    print(f"downloading metadata/pages for {len(rows)} books in {colls}; token={'yes' if os.environ.get('HF_TOKEN') else 'no'}", flush=True)
    jobs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in rows:
            jobs.append(ex.submit(fetch, r["book_id"], r["directory"], "manifest.json", None))
            jobs.append(ex.submit(fetch, r["book_id"], r["directory"], "toc.jsonl", None))
        for f in concurrent.futures.as_completed(jobs):
            bid, name, status = f.result()
            if status.startswith("FAILED"):
                print("META", bid, name, status, flush=True)
        jobs2 = []
        for r in rows:
            jobs2.append(ex.submit(fetch, r["book_id"], r["directory"], "pages.jsonl", r["pages_bytes"]))
        done = 0
        for f in concurrent.futures.as_completed(jobs2):
            bid, name, status = f.result(); done += 1
            if status.startswith("FAILED") or done % 50 == 0:
                print(f"PAGES {done}/{len(rows)} {bid} {status}", flush=True)
    conn.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
