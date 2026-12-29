import gzip, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARTIFACTS, connect
conn = connect()
out_dir = ARTIFACTS / "approved_embed_inputs"; out_dir.mkdir(parents=True, exist_ok=True)
variant = "fc450"
path = out_dir / f"approved_{variant}.jsonl.gz"
n = 0
with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
    for r in conn.execute("SELECT chunk_id, book_id, embedding_token_count AS token_count, embedding_text FROM chunks WHERE variant=? AND embedding_text IS NOT NULL ORDER BY book_id, chunk_index", (variant,)):
        f.write(json.dumps({"chunk_id": r["chunk_id"], "book_id": r["book_id"], "token_count": r["token_count"], "embed_text": r["embedding_text"]}, ensure_ascii=False) + "\n")
        n += 1
print(f"{n} rows -> {path} ({path.stat().st_size/1e6:.2f} MB)")
conn.close()
