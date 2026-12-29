#!/usr/bin/env python3
"""Ingest the approved Shamela corpus (variant fc450) into Qdrant.

Inputs:
  * embeddings parquet shards written by scripts/kaggle_embed_mizan.py
  * lean chunks DB (data/fc450_chunks.sqlite, read-only): text + chunk metadata
  * main DB (data/shamela_pilot.sqlite, read-only): approved_books + author_allowlist

Writes named dense (768d Cosine) + sparse BM25 (Qdrant/bm25, language=arabic, IDF)
vectors, grouped into the collections hadith, athar, tafsir, hadith_studies, books.
Physical collections are named approved_<collection>_<version>_<generation> and are
published through aliases approved_<collection>_<version> (blue/green friendly).
No text is stored in Qdrant; payload carries metadata only.

Run with the qdrant-env Python:
  /tmp/opencode/qdrant-env/bin/python scripts/ingest_approved_qdrant.py --dry-run
"""
from __future__ import annotations

import argparse
import glob as globmod
import json
import os
import re
import sqlite3
import sys
import time
import uuid
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence
from urllib.parse import quote

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import normalize_arabic  # noqa: E402

COLLECTIONS = ("hadith", "athar", "tafsir", "hadith_studies", "books")
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"
DENSE_DIM = 768
HNSW_M = 16
HNSW_EF_CONSTRUCT = 128
QUERY_OVERSAMPLING = 3.0
SPARSE_MODEL_NAME = "Qdrant/bm25"
SPARSE_LANGUAGE = "arabic"
POINT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "shamela-rag/approved-corpus/v1")
CHUNK_METADATA_COLS = (
    "chunk_index",
    "text",
    "embed_text",
    "lexical_text",
    "token_count",
    "page_start",
    "page_end",
    "shamela_page_start",
    "shamela_page_end",
    "heading",
    "unit_type",
    "has_footnotes",
    "content_class",
)
EMBEDDING_COLS = (
    "chunk_id",
    "book_id",
    "token_count",
    "chunk_variant",
    "embedding",
    "dim",
    "model",
    "max_seq_length",
)
SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_]*$")


class IngestError(RuntimeError):
    """User-facing error with a clear, actionable message."""


def log(message: str) -> None:
    print(message, flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Ingest approved Shamela fc450 chunks (dense Mizan + sparse BM25) into Qdrant.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--chunks-db", default=str(ROOT / "data" / "fc450_chunks.sqlite"),
                    help="Lean chunks SQLite DB (opened read-only)")
    ap.add_argument("--main-db", default=str(ROOT / "data" / "shamela_pilot.sqlite"),
                    help="Main DB with approved_books + author_allowlist (opened read-only)")
    ap.add_argument("--embeddings", nargs="+", action="extend", default=None, metavar="PARQUET",
                    help="Embedding parquet file(s), a directory (all *.parquet) or a glob pattern")
    ap.add_argument("--variant", default="fc450", help="Chunk variant to ingest / expect in parquet")
    ap.add_argument("--collections", default="all",
                    help="'all' or comma list of: " + ", ".join(COLLECTIONS))
    ap.add_argument("--batch-size", type=int, default=256,
                    help="Parquet read and Qdrant upsert batch size")
    ap.add_argument("--limit", type=int, default=0,
                    help="Smoke-test limit: max points to ingest (0 = all); in --dry-run, max embedding rows to scan")
    ap.add_argument("--threads", type=int, default=4, help="FastEmbed BM25 threads")
    ap.add_argument("--skip-sparse", action="store_true", help="Skip BM25 sparse vectors (dense only)")
    ap.add_argument("--sparse-cache-dir", default=None,
                    help="FastEmbed cache dir (default: FASTEMBED_CACHE_PATH or /tmp/fastembed_cache)")
    ap.add_argument("--heading-index", choices=["keyword", "text"], default="keyword",
                    help="Payload index type for 'heading' (text only if heading full-text filters are used)")
    ap.add_argument("--collection-version", default="v1", help="Alias suffix: approved_<collection>_<version>")
    ap.add_argument("--generation", default="blue",
                    help="Physical collection suffix for blue/green: approved_<collection>_<version>_<generation>")
    ap.add_argument("--qdrant-url", default=None, help="Qdrant server URL, e.g. http://localhost:6333")
    ap.add_argument("--qdrant-api-key", default=None, help="Qdrant API key (default: env QDRANT_API_KEY)")
    ap.add_argument("--local-path", default=None,
                    help="Use embedded local Qdrant at this path (':memory:' for in-memory smoke tests)")
    ap.add_argument("--timeout", type=int, default=60, help="Qdrant client timeout (seconds)")
    ap.add_argument("--create", action="store_true", help="Create missing physical collections and payload indexes")
    ap.add_argument("--upsert", action="store_true", help="Generate BM25 (unless --skip-sparse) and upsert points")
    ap.add_argument("--recreate-payload-indexes", action="store_true",
                    help="Delete and recreate all payload indexes on the target collections")
    ap.add_argument("--activate-alias", action="store_true",
                    help="Atomically point alias approved_<collection>_<version> at this generation (after success)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Validate config and report metadata/embedding stats without connecting or writing")
    return ap


@dataclass(frozen=True)
class BookMeta:
    book_id: int
    collection: str
    content_class: str | None
    author: str | None
    author_death_hijri: int | None
    category: str | None
    book_type_label: str | None


def physical_collection_name(collection: str, version: str, generation: str) -> str:
    return f"approved_{collection}_{version}_{generation}"


def alias_name(collection: str, version: str) -> str:
    return f"approved_{collection}_{version}"


def parse_collections(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(COLLECTIONS)
    names: list[str] = []
    for part in raw.split(","):
        name = part.strip()
        if not name:
            continue
        if name not in COLLECTIONS:
            raise IngestError(f"Unknown collection {name!r}; valid values: all, {', '.join(COLLECTIONS)}")
        if name not in names:
            names.append(name)
    if not names:
        raise IngestError("--collections is empty; use 'all' or a comma-separated list")
    return names


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise IngestError("--batch-size must be > 0")
    if args.limit < 0:
        raise IngestError("--limit must be >= 0 (0 = no limit)")
    if args.threads <= 0:
        raise IngestError("--threads must be > 0")
    if not SAFE_LABEL_RE.fullmatch(args.collection_version):
        raise IngestError("--collection-version must match [A-Za-z0-9][A-Za-z0-9_]*")
    if not SAFE_LABEL_RE.fullmatch(args.generation):
        raise IngestError("--generation must match [A-Za-z0-9][A-Za-z0-9_]*")
    if args.local_path and args.qdrant_url:
        raise IngestError("Use either --qdrant-url or --local-path, not both")
    if not args.dry_run:
        if not args.qdrant_url and not args.local_path:
            raise IngestError("No Qdrant target: pass --qdrant-url or --local-path, or use --dry-run")
        if not (args.create or args.upsert or args.recreate_payload_indexes or args.activate_alias):
            raise IngestError(
                "Nothing to do: pass --create and/or --upsert (optionally --recreate-payload-indexes, "
                "--activate-alias), or --dry-run to validate"
            )


def describe_config(args: argparse.Namespace, collections: Sequence[str]) -> None:
    embedding_desc = ", ".join(args.embeddings) if args.embeddings else "(not provided)"
    target = "dry-run (no connection)" if args.dry_run else (
        f"local:{args.local_path}" if args.local_path else f"url:{args.qdrant_url}"
    )
    log("=== configuration ===")
    log(f"target={target}")
    log(f"chunks_db={args.chunks_db} (read-only)")
    log(f"main_db={args.main_db} (read-only)")
    log(f"embeddings={embedding_desc}")
    log(f"variant={args.variant} collections={','.join(collections)}")
    for coll in collections:
        log(f"  {coll}: physical={physical_collection_name(coll, args.collection_version, args.generation)} "
            f"alias={alias_name(coll, args.collection_version)}")
    sparse_desc = "off (--skip-sparse)" if args.skip_sparse else f"on ({SPARSE_MODEL_NAME}, language={SPARSE_LANGUAGE}, threads={args.threads})"
    log(f"batch_size={args.batch_size} limit={args.limit or 'all'} sparse={sparse_desc} heading_index={args.heading_index}")
    log(f"collection config: dense={DENSE_DIM}d Cosine on_disk; sparse={SPARSE_VECTOR_NAME} IDF index on_disk; "
        f"binary quantization 1-bit (rescore default on, quantized in RAM); "
        f"hnsw m={HNSW_M} ef_construct={HNSW_EF_CONSTRUCT} on_disk; payload on_disk")
    log(f"query defaults: rescore=True oversampling={QUERY_OVERSAMPLING} (apply via SearchParams at query time)")


def open_sqlite_ro(path: Path, label: str, required_tables: Sequence[str] = ()) -> sqlite3.Connection:
    p = Path(path).expanduser()
    if not p.exists():
        raise IngestError(f"{label} not found: {p}")
    if not p.is_file():
        raise IngestError(f"{label} is not a file: {p}")
    uri = "file:" + quote(str(p.resolve()), safe="/") + "?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        tables = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    except sqlite3.Error as exc:
        raise IngestError(f"Cannot open {label} read-only at {p}: {exc}") from exc
    missing = [t for t in required_tables if t not in tables]
    if missing:
        conn.close()
        raise IngestError(
            f"{label} at {p} is missing table(s): {', '.join(missing)} "
            f"(found: {', '.join(sorted(tables)) or 'none'})"
        )
    return conn


def sanitize_death(value: Any) -> int | None:
    if value is None:
        return None
    try:
        death = int(value)
    except (TypeError, ValueError):
        return None
    if death >= 99999 or death < 0:
        return None
    return death


def table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}


def load_book_meta(conn: sqlite3.Connection) -> dict[int, BookMeta]:
    tables = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "approved_books" not in tables:
        raise IngestError("Main DB has no 'approved_books' table")
    ab_cols = table_columns(conn, "approved_books")
    required = {"book_id", "collection", "content_class", "author", "category_name_ar", "book_type_label", "main_author_id"}
    missing = required - ab_cols
    if missing:
        raise IngestError(f"approved_books is missing column(s): {', '.join(sorted(missing))}")
    joins: list[str] = []
    death_exprs: list[str] = []
    if "author_allowlist" in tables and {"author_id", "death"} <= table_columns(conn, "author_allowlist"):
        joins.append("LEFT JOIN author_allowlist aa ON aa.author_id = ab.main_author_id")
        death_exprs.append("aa.death")
    if "books" in tables and {"book_id", "main_author_death_hijri"} <= table_columns(conn, "books"):
        joins.append("LEFT JOIN books b ON b.book_id = ab.book_id")
        death_exprs.append("b.main_author_death_hijri")
    death_expr = f"COALESCE({', '.join(death_exprs)})" if death_exprs else "NULL"
    sql = (
        "SELECT ab.book_id, ab.collection, ab.content_class, ab.author, ab.category_name_ar, "
        f"ab.book_type_label, {death_expr} AS author_death "
        f"FROM approved_books ab {' '.join(joins)}"
    )
    out: dict[int, BookMeta] = {}
    bad_collections: dict[str, list[int]] = defaultdict(list)
    for row in conn.execute(sql):
        book_id = int(row["book_id"])
        collection = (row["collection"] or "").strip()
        if collection not in COLLECTIONS:
            bad_collections[collection].append(book_id)
            continue
        out[book_id] = BookMeta(
            book_id=book_id,
            collection=collection,
            content_class=row["content_class"] or None,
            author=row["author"] or None,
            author_death_hijri=sanitize_death(row["author_death"]),
            category=row["category_name_ar"] or None,
            book_type_label=row["book_type_label"] or None,
        )
    if bad_collections:
        sample = {k: v[:5] for k, v in bad_collections.items()}
        raise IngestError(f"approved_books has books in unsupported collection(s): {sample}")
    if not out:
        raise IngestError("approved_books is empty; nothing approved to ingest")
    return out


class LeanChunks:
    """Read-only accessor for the lean fc450 chunks DB."""

    def __init__(self, path: Path, variant: str):
        p = Path(path).expanduser()
        if not p.exists():
            raise IngestError(
                f"Lean chunks DB not found: {p}. It is built separately from the fc450 shards "
                "(data/fc450_part*.sqlite -> data/fc450_chunks.sqlite); wait for it to be finalized, "
                "or use --dry-run to validate config without it."
            )
        self.path = p
        self.variant = variant
        self.conn = open_sqlite_ro(p, "Lean chunks DB", required_tables=("chunks",))
        cols = table_columns(self.conn, "chunks")
        if "chunk_id" not in cols or "book_id" not in cols:
            self.conn.close()
            raise IngestError(f"Lean chunks DB {p} table 'chunks' needs chunk_id and book_id columns (found: {sorted(cols)})")
        self.text_cols = [c for c in ("lexical_text", "embed_text", "text") if c in cols]
        if not self.text_cols:
            self.conn.close()
            raise IngestError(
                f"Lean chunks DB {p} table 'chunks' has no text column; expected one of text, embed_text, lexical_text "
                f"(found: {sorted(cols)})"
            )
        self.has_variant = "variant" in cols
        self.select_cols = ["chunk_id", "book_id"] + [
            c for c in CHUNK_METADATA_COLS if c in cols and c not in ("chunk_id", "book_id")
        ]

    def close(self) -> None:
        self.conn.close()

    def _variant_clause(self) -> str:
        return " AND variant=?" if self.has_variant else ""

    def fetch(self, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for i in range(0, len(ids), 500):
            batch = list(dict.fromkeys(ids[i:i + 500]))
            if not batch:
                continue
            placeholders = ",".join("?" * len(batch))
            sql = (f"SELECT {', '.join(self.select_cols)} FROM chunks "
                   f"WHERE chunk_id IN ({placeholders}){self._variant_clause()}")
            params: list[Any] = list(batch)
            if self.has_variant:
                params.append(self.variant)
            for row in self.conn.execute(sql, params):
                out[row["chunk_id"]] = dict(row)
        return out

    def fetch_ids(self, ids: Sequence[str]) -> dict[str, int]:
        out: dict[str, int] = {}
        for i in range(0, len(ids), 500):
            batch = list(dict.fromkeys(ids[i:i + 500]))
            if not batch:
                continue
            placeholders = ",".join("?" * len(batch))
            sql = f"SELECT chunk_id, book_id FROM chunks WHERE chunk_id IN ({placeholders}){self._variant_clause()}"
            params: list[Any] = list(batch)
            if self.has_variant:
                params.append(self.variant)
            for row in self.conn.execute(sql, params):
                out[row["chunk_id"]] = int(row["book_id"])
        return out

    def count(self) -> int:
        sql = "SELECT count(*) AS n FROM chunks" + (" WHERE variant=?" if self.has_variant else "")
        params = (self.variant,) if self.has_variant else ()
        return int(self.conn.execute(sql, params).fetchone()["n"])

    def count_by_book(self) -> dict[int, int]:
        sql = "SELECT book_id, count(*) AS n FROM chunks" + (" WHERE variant=?" if self.has_variant else "") + " GROUP BY book_id"
        params = (self.variant,) if self.has_variant else ()
        return {int(r["book_id"]): int(r["n"]) for r in self.conn.execute(sql, params)}


def resolve_embedding_files(specs: Sequence[str] | None) -> tuple[list[Path], list[str]]:
    if not specs:
        return [], ["no --embeddings path/glob/dir provided"]
    files: list[Path] = []
    seen: set[Path] = set()
    missing: list[str] = []
    for spec in specs:
        expanded = os.path.expanduser(spec)
        candidates: list[Path] = []
        if any(ch in expanded for ch in "*?["):
            candidates = [Path(p) for p in sorted(globmod.glob(expanded, recursive=True)) if Path(p).is_file()]
            if not candidates:
                missing.append(f"{spec} (glob matched no files)")
                continue
        else:
            p = Path(expanded)
            if p.is_dir():
                candidates = sorted(x for x in p.glob("*.parquet") if x.is_file())
                if not candidates:
                    missing.append(f"{spec} (directory contains no *.parquet)")
                    continue
            elif p.is_file():
                candidates = [p]
            else:
                missing.append(f"{spec} (does not exist)")
                continue
        for cand in candidates:
            resolved = cand.resolve()
            if resolved not in seen:
                seen.add(resolved)
                files.append(resolved)
    return files, missing


def validate_embedding_row(row: dict[str, Any], dim: int = DENSE_DIM) -> None:
    cid = row.get("chunk_id")
    if not isinstance(cid, str) or not cid:
        raise IngestError(f"Embedding row has invalid chunk_id: {cid!r}")
    row_dim = row.get("dim")
    try:
        row_dim_int = int(row_dim) if row_dim is not None else None
    except (TypeError, ValueError):
        row_dim_int = None
    if row_dim_int != dim:
        raise IngestError(f"chunk {cid}: embedding dim={row_dim!r}, expected {dim}")
    raw = row.get("embedding")
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise IngestError(f"chunk {cid}: embedding column is {type(raw).__name__}, expected binary fp16 bytes")
    if len(raw) != dim * 2:
        raise IngestError(f"chunk {cid}: embedding has {len(raw)} bytes, expected {dim * 2} bytes for fp16 dim={dim}")


def decode_dense(raw: bytes | bytearray | memoryview, chunk_id: str) -> list[float]:
    import numpy as np

    vec = np.frombuffer(bytes(raw), dtype=np.float16).astype(np.float32)
    if vec.size != DENSE_DIM:
        raise IngestError(f"chunk {chunk_id}: decoded dense vector has {vec.size} dims, expected {DENSE_DIM}")
    if not np.all(np.isfinite(vec)):
        raise IngestError(f"chunk {chunk_id}: dense vector contains NaN/Inf")
    return vec.tolist()


class EmbeddingStream:
    """Streams variant-filtered embedding rows from parquet shards, validating each row."""

    def __init__(self, files: Sequence[Path], variant: str, batch_size: int, limit: int = 0):
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise IngestError(
                "pyarrow is required to read embedding parquet files; install requirements-shamela.txt"
            ) from exc
        self.pq = pq
        self.files = list(files)
        self.variant = variant
        self.batch_size = batch_size
        self.limit = limit
        self.schemas: list[tuple[Path, set[str]]] = []
        self.total_rows = 0
        for path in self.files:
            try:
                pf = pq.ParquetFile(path)
            except Exception as exc:
                raise IngestError(f"Cannot read embedding parquet {path}: {exc}") from exc
            names = set(pf.schema_arrow.names)
            missing = [c for c in ("chunk_id", "embedding", "dim") if c not in names]
            if missing:
                raise IngestError(
                    f"Embedding parquet {path} is missing column(s) {missing}; found: {sorted(names)}"
                )
            self.schemas.append((path, names))
            self.total_rows += pf.metadata.num_rows
        self.examined = 0
        self.emitted = 0
        self.variant_skipped = 0
        self.stopped_early = False
        self.seen: set[str] = set()
        self.dim_counts: Counter[int] = Counter()
        self.models: Counter[str] = Counter()
        self.max_seq_lengths: Counter[int] = Counter()

    def __iter__(self) -> Iterator[tuple[Path, list[dict[str, Any]]]]:
        for path, names in self.schemas:
            pf = self.pq.ParquetFile(path)
            cols = [c for c in EMBEDDING_COLS if c in names]
            has_variant = "chunk_variant" in names
            try:
                batch_iter = pf.iter_batches(batch_size=self.batch_size, columns=cols)
                for batch in batch_iter:
                    rows = batch.to_pylist()
                    out: list[dict[str, Any]] = []
                    for row in rows:
                        if self.limit and self.emitted >= self.limit:
                            self.stopped_early = True
                            if out:
                                yield path, out
                            return
                        self.examined += 1
                        if has_variant and row.get("chunk_variant") != self.variant:
                            self.variant_skipped += 1
                            continue
                        validate_embedding_row(row)
                        cid = row["chunk_id"]
                        if cid in self.seen:
                            raise IngestError(
                                f"Duplicate chunk_id {cid!r} in embedding shards near {path}; "
                                "deduplicate/merge parquet shards before ingesting"
                            )
                        self.seen.add(cid)
                        self.dim_counts[int(row["dim"])] += 1
                        model = row.get("model")
                        if model:
                            self.models[str(model)] += 1
                        seq = row.get("max_seq_length")
                        if seq is not None:
                            self.max_seq_lengths[int(seq)] += 1
                        out.append(row)
                        self.emitted += 1
                    if out:
                        yield path, out
            except IngestError:
                raise
            except Exception as exc:
                raise IngestError(f"Failed reading embedding parquet {path}: {exc}") from exc


def sparse_text_for(row: dict[str, Any], text_cols: Sequence[str]) -> str:
    for col in text_cols:
        value = row.get(col)
        if value:
            return normalize_arabic(str(value))
    return ""


def to_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def build_payload(chunk: dict[str, Any], meta: BookMeta, token_count_fallback: Any = None) -> dict[str, Any]:
    heading = chunk.get("heading")
    heading = str(heading) if heading not in (None, "") else None
    content_class = chunk.get("content_class") or meta.content_class
    token_count = chunk.get("token_count")
    if token_count is None:
        token_count = token_count_fallback
    return {
        "chunk_id": chunk["chunk_id"],
        "book_id": int(chunk["book_id"]),
        "collection": meta.collection,
        "content_class": content_class,
        "unit_type": chunk.get("unit_type") or "section",
        "heading": heading,
        "page_start": to_int(chunk.get("page_start")),
        "page_end": to_int(chunk.get("page_end")),
        "shamela_page_start": to_int(chunk.get("shamela_page_start")),
        "shamela_page_end": to_int(chunk.get("shamela_page_end")),
        "chunk_index": to_int(chunk.get("chunk_index")),
        "token_count": to_int(token_count),
        "author": meta.author,
        "author_death_hijri": meta.author_death_hijri,
        "category": meta.category,
        "book_type_label": meta.book_type_label,
        "has_footnotes": bool(chunk.get("has_footnotes") or 0),
    }


def point_id_for(chunk_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, chunk_id))


def qdrant_imports():
    try:
        from qdrant_client import QdrantClient, models
    except ImportError as exc:
        raise IngestError(
            "qdrant-client is required; install requirements-shamela.txt"
        ) from exc
    return QdrantClient, models


def payload_index_specs(heading_index: str) -> dict[str, str]:
    return {
        "collection": "keyword",
        "content_class": "keyword",
        "unit_type": "keyword",
        "author": "keyword",
        "category": "keyword",
        "book_type_label": "keyword",
        "chunk_id": "keyword",
        "heading": heading_index,
        "book_id": "integer",
        "author_death_hijri": "integer",
        "page_start": "integer",
        "chunk_index": "integer",
        "has_footnotes": "bool",
    }


def build_quantization_config(models: Any):
    binary_fields = getattr(models.BinaryQuantizationConfig, "model_fields", {})
    if "always_ram" in binary_fields:
        binary_cfg = models.BinaryQuantizationConfig(always_ram=True)
    elif "memory" in binary_fields:
        binary_cfg = models.BinaryQuantizationConfig(memory=models.Memory.PINNED)
    else:
        binary_cfg = models.BinaryQuantizationConfig()
    outer_fields = getattr(models.BinaryQuantization, "model_fields", {})
    if "rescore" in outer_fields:
        return models.BinaryQuantization(binary=binary_cfg, rescore=True)
    return models.BinaryQuantization(binary=binary_cfg)


def collection_create_kwargs(models: Any) -> dict[str, Any]:
    dense_kwargs: dict[str, Any] = {
        "size": DENSE_DIM, "distance": models.Distance.COSINE, "on_disk": True
    }
    if "datatype" in getattr(models.VectorParams, "model_fields", {}):
        dense_kwargs["datatype"] = "float16"
    return {
        "vectors_config": {
            DENSE_VECTOR_NAME: models.VectorParams(**dense_kwargs),
        },
        "sparse_vectors_config": {
            SPARSE_VECTOR_NAME: models.SparseVectorParams(
                modifier=models.Modifier.IDF,
                index=models.SparseIndexParams(on_disk=True),
            ),
        },
        "on_disk_payload": True,
        "hnsw_config": models.HnswConfigDiff(m=HNSW_M, ef_construct=HNSW_EF_CONSTRUCT, on_disk=True),
        "quantization_config": build_quantization_config(models),
    }


def index_field_schema(models: Any, kind: str) -> Any:
    if kind == "keyword":
        return models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, on_disk=True)
    if kind == "integer":
        return models.IntegerIndexParams(type=models.IntegerIndexType.INTEGER, on_disk=True)
    if kind == "bool":
        return models.BoolIndexParams(type=models.BoolIndexType.BOOL, on_disk=True)
    if kind == "text":
        return models.TextIndexParams(
            type=models.TextIndexType.TEXT,
            tokenizer=models.TokenizerType.WORD,
            min_token_len=2,
            max_token_len=64,
            lowercase=True,
            on_disk=True,
        )
    raise IngestError(f"Unsupported payload index kind: {kind}")


def create_qdrant_client(args: argparse.Namespace):
    QdrantClient, models = qdrant_imports()
    if args.local_path:
        warnings.filterwarnings("ignore", message=r"Payload indexes have no effect in the local Qdrant.*")
        warnings.filterwarnings("ignore", message=r"Local mode performs exact \(brute-force\) search.*")
        warnings.filterwarnings("ignore", message=r"Local mode is not recommended.*")
        if args.local_path == ":memory:":
            client = QdrantClient(":memory:")
        else:
            client = QdrantClient(path=args.local_path)
        log("Qdrant backend: embedded local mode (quantization/HNSW/IDF/payload-index settings are accepted "
            "but not applied server-side; use only for smoke tests)")
        return client, models
    api_key = args.qdrant_api_key or os.environ.get("QDRANT_API_KEY")
    client = QdrantClient(url=args.qdrant_url, api_key=api_key, timeout=args.timeout)
    log(f"Qdrant backend: url={args.qdrant_url} api_key={'set' if api_key else 'unset'}")
    return client, models


def ensure_collection(
    client: Any,
    models: Any,
    name: str,
    create: bool,
    recreate_indexes: bool,
    heading_index: str,
) -> None:
    existed = client.collection_exists(name)
    if not existed:
        if not create:
            raise IngestError(
                f"Collection {name!r} does not exist. Re-run with --create (check --generation, "
                "--collection-version and the Qdrant target)."
            )
        log(f"creating collection {name}")
        client.create_collection(collection_name=name, **collection_create_kwargs(models))
    specs = payload_index_specs(heading_index)
    if recreate_indexes:
        if existed:
            for field in specs:
                try:
                    client.delete_payload_index(name, field, wait=True)
                except Exception as exc:
                    log(f"note: payload index {field} not deleted on {name}: {exc}")
        for field, kind in specs.items():
            client.create_payload_index(name, field, field_schema=index_field_schema(models, kind), wait=True)
        log(f"recreated {len(specs)} payload indexes on {name}")
    elif create:
        try:
            existing = set((client.get_collection(name).payload_schema or {}).keys())
        except Exception:
            existing = set()
        created = []
        for field, kind in specs.items():
            if field in existing:
                continue
            client.create_payload_index(name, field, field_schema=index_field_schema(models, kind), wait=True)
            created.append(field)
        if created:
            log(f"created payload indexes on {name}: {', '.join(created)}")


def ensure_alias(client: Any, models: Any, alias: str, target: str, activate: bool) -> None:
    aliases = {a.alias_name: a.collection_name for a in (client.get_aliases().aliases or [])}
    current = aliases.get(alias)
    if current == target:
        return
    if current is None:
        client.update_collection_aliases([
            models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name=target, alias_name=alias))
        ])
        log(f"alias {alias} -> {target} (created)")
        return
    if activate:
        client.update_collection_aliases([
            models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)),
            models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name=target, alias_name=alias)),
        ])
        log(f"alias {alias} switched {current} -> {target}")
    else:
        log(f"WARNING: alias {alias} points to {current}, not {target}; left unchanged "
            "(use --activate-alias to switch atomically after validation)")


def load_sparse_model(args: argparse.Namespace):
    try:
        from fastembed import SparseTextEmbedding
    except ImportError as exc:
        raise IngestError(
            "fastembed is required for BM25 sparse vectors; install requirements-shamela.txt "
            "or pass --skip-sparse for dense-only ingestion"
        ) from exc
    kwargs: dict[str, Any] = {"model_name": SPARSE_MODEL_NAME, "language": SPARSE_LANGUAGE, "threads": args.threads}
    if args.sparse_cache_dir:
        kwargs["cache_dir"] = args.sparse_cache_dir
    t0 = time.time()
    try:
        model = SparseTextEmbedding(**kwargs)
    except Exception as exc:
        raise IngestError(
            f"Failed loading FastEmbed {SPARSE_MODEL_NAME} (language={SPARSE_LANGUAGE}): {exc}. "
            "Set FASTEMBED_CACHE_PATH/--sparse-cache-dir to a warm cache or use --skip-sparse."
        ) from exc
    log(f"loaded FastEmbed {SPARSE_MODEL_NAME} language={SPARSE_LANGUAGE} threads={args.threads} "
        f"in {time.time() - t0:.1f}s")
    return model


def run_dry_run(args: argparse.Namespace, collections: Sequence[str]) -> int:
    notes: list[str] = []
    log("=== DRY RUN: validating configuration only (no Qdrant connection, no writes) ===")
    describe_config(args, collections)

    book_meta: dict[int, BookMeta] | None = None
    try:
        main_conn = open_sqlite_ro(Path(args.main_db), "Main DB")
        try:
            book_meta = load_book_meta(main_conn)
        finally:
            main_conn.close()
        coll_books = Counter(m.collection for m in book_meta.values())
        no_death = sum(1 for m in book_meta.values() if m.author_death_hijri is None)
        log(f"main_db: approved_books={len(book_meta)} by_collection={ {c: coll_books.get(c, 0) for c in collections} } "
            f"other_collections={sum(v for k, v in coll_books.items() if k not in collections)} "
            f"books_without_death_hijri={no_death}")
    except IngestError as exc:
        notes.append(f"main DB unavailable: {exc}")
        log(f"WARNING: {notes[-1]}")

    lean: LeanChunks | None = None
    db_coll_counts: Counter[str] = Counter()
    db_total = 0
    try:
        lean = LeanChunks(Path(args.chunks_db), args.variant)
        db_book_counts = lean.count_by_book()
        db_total = sum(db_book_counts.values())
        if book_meta is not None:
            unmapped = []
            for bid, n in db_book_counts.items():
                meta = book_meta.get(bid)
                if meta is None:
                    unmapped.append((bid, n))
                elif meta.collection in collections:
                    db_coll_counts[meta.collection] += n
            log(f"chunks_db: variant={args.variant} chunks={db_total} selected_collection_chunks={dict(db_coll_counts)}")
            if unmapped:
                notes.append(f"{len(unmapped)} book_id(s) in chunks DB are not in approved_books (e.g. {unmapped[:5]})")
                log(f"WARNING: {notes[-1]}")
        else:
            log(f"chunks_db: variant={args.variant} chunks={db_total} (by-collection mapping unavailable: main DB not loaded)")
        log(f"chunks_db text columns: {', '.join(lean.text_cols)} (BM25 input will be normalized with normalize_arabic)")
    except IngestError as exc:
        notes.append(f"chunks DB unavailable: {exc}")
        log(f"WARNING: {notes[-1]}")

    emb_files: list[Path] = []
    if not args.embeddings:
        notes.append("no --embeddings provided; embedding checks skipped")
        log(f"WARNING: {notes[-1]}")
    else:
        emb_files, missing = resolve_embedding_files(args.embeddings)
        for item in missing:
            notes.append(f"embeddings not available: {item}")
            log(f"WARNING: {notes[-1]}")
    if emb_files:
        stream = EmbeddingStream(emb_files, args.variant, args.batch_size, limit=args.limit)
        log(f"embeddings: {len(emb_files)} file(s) total_rows={stream.total_rows}: "
            + ", ".join(f"{p.name}({p.stat().st_size / 1e6:.1f}MB)" for p in emb_files))
        rows_seen = 0
        matched_total = 0
        orphan = 0
        orphan_samples: list[str] = []
        book_mismatch = 0
        matched_books: Counter[int] = Counter()
        first_vector_checked = False
        for path, rows in stream:
            rows_seen += len(rows)
            if not first_vector_checked:
                decode_dense(rows[0]["embedding"], rows[0]["chunk_id"])
                first_vector_checked = True
            if lean is not None:
                id_book = lean.fetch_ids([r["chunk_id"] for r in rows])
                for row in rows:
                    cid = row["chunk_id"]
                    bid = id_book.get(cid)
                    if bid is None:
                        orphan += 1
                        if len(orphan_samples) < 5:
                            orphan_samples.append(cid)
                        continue
                    matched_total += 1
                    matched_books[bid] += 1
                    if row.get("book_id") is not None and int(row["book_id"]) != bid:
                        book_mismatch += 1
        partial = stream.stopped_early
        log(f"embeddings scan: rows_checked={rows_seen} variant={args.variant} variant_skipped={stream.variant_skipped} "
            f"matched_chunks={matched_total if lean is not None else 'n/a'} orphan_embeddings={orphan if lean is not None else 'n/a'} "
            f"dims={dict(stream.dim_counts)} models={dict(stream.models)} max_seq_lengths={dict(stream.max_seq_lengths)}")
        if orphan_samples:
            log(f"orphan embedding samples: {orphan_samples}")
        if book_mismatch:
            raise IngestError(f"{book_mismatch} embedding rows disagree with chunk DB book_id")
        if lean is not None and book_meta is not None:
            matched_coll: Counter[str] = Counter()
            for bid, n in matched_books.items():
                meta = book_meta.get(bid)
                if meta is not None and meta.collection in collections:
                    matched_coll[meta.collection] += n
            if partial:
                log(f"coverage: PARTIAL (--limit={args.limit}); matched_by_collection={dict(matched_coll)}")
            else:
                missing_coll = {c: max(db_coll_counts[c] - matched_coll[c], 0) for c in collections}
                missing_total = sum(missing_coll.values())
                log(f"coverage: chunks_with_embedding={sum(matched_coll.values())} chunks_without_embedding={missing_total} "
                    f"by_collection={missing_coll} orphan_embeddings={orphan}")
                if missing_total or orphan:
                    notes.append(f"coverage mismatch: chunks_without_embedding={missing_total}, orphan_embeddings={orphan}")
        elif lean is not None:
            log("coverage: not computed (main DB unavailable)")
        else:
            log("coverage: not computed (chunks DB unavailable)")
    if lean is not None:
        lean.close()
    log(f"DRY RUN COMPLETE (no Qdrant connection, no writes); warnings={len(notes)}")
    for note in notes:
        log(f"  warning: {note}")
    return 0


def run_ingest(args: argparse.Namespace, collections: Sequence[str]) -> int:
    describe_config(args, collections)
    want_ingest = bool(args.upsert)
    lean: LeanChunks | None = None
    book_meta: dict[int, BookMeta] | None = None
    stream: EmbeddingStream | None = None
    emb_files: list[Path] = []

    if want_ingest:
        main_conn = open_sqlite_ro(Path(args.main_db), "Main DB")
        try:
            book_meta = load_book_meta(main_conn)
        finally:
            main_conn.close()
        coll_books = Counter(m.collection for m in book_meta.values())
        log(f"main_db: approved_books={len(book_meta)} by_collection={ {c: coll_books.get(c, 0) for c in collections} }")

        try:
            lean = LeanChunks(Path(args.chunks_db), args.variant)
            db_total = lean.count()
            log(f"chunks_db: variant={args.variant} chunks={db_total} text_columns={','.join(lean.text_cols)}")

            emb_files, missing = resolve_embedding_files(args.embeddings)
            if missing:
                raise IngestError(
                    "Embedding parquet input(s) not found: " + "; ".join(missing)
                    + ". After Kaggle embedding, place shards in a directory and pass it to --embeddings."
                )
            stream = EmbeddingStream(emb_files, args.variant, args.batch_size)
            log(f"embeddings: {len(emb_files)} file(s), total_rows={stream.total_rows}: "
                + ", ".join(p.name for p in emb_files))
        except Exception:
            if lean is not None:
                lean.close()
                lean = None
            raise

    client = None
    try:
        client, models = create_qdrant_client(args)
    except Exception:
        if lean is not None:
            lean.close()
        raise

    processed: Counter[str] = Counter()
    skipped_collection = 0
    empty_sparse = 0
    t_start = time.time()
    try:
        if args.create or args.recreate_payload_indexes:
            for coll in collections:
                ensure_collection(
                    client, models, physical_collection_name(coll, args.collection_version, args.generation),
                    create=args.create, recreate_indexes=args.recreate_payload_indexes, heading_index=args.heading_index,
                )
        else:
            for coll in collections:
                phys = physical_collection_name(coll, args.collection_version, args.generation)
                if not client.collection_exists(phys):
                    raise IngestError(
                        f"Collection {phys!r} does not exist. Re-run with --create (check --generation, "
                        "--collection-version and the Qdrant target)."
                    )

        if want_ingest:
            assert lean is not None and book_meta is not None and stream is not None
            sparse_model = None if args.skip_sparse else load_sparse_model(args)
            selected = set(collections)
            processed_points = 0
            last_log = time.time()
            log(f"starting upsert: batch_size={args.batch_size} limit={args.limit or 'all'} "
                f"sparse={'off' if args.skip_sparse else 'on'}")
            for path, rows in stream:
                if args.limit and processed_points >= args.limit:
                    break
                chunk_by_id = lean.fetch([r["chunk_id"] for r in rows])
                missing_chunks = [r["chunk_id"] for r in rows if r["chunk_id"] not in chunk_by_id]
                if missing_chunks:
                    raise IngestError(
                        f"{len(missing_chunks)} embedding chunk_id(s) not found in chunks DB variant={args.variant} "
                        f"(e.g. {missing_chunks[:5]}); check --embeddings / --variant / --chunks-db consistency"
                    )
                selected_rows: list[tuple[dict[str, Any], dict[str, Any], BookMeta]] = []
                missing_books: list[int] = []
                for r in rows:
                    chunk = chunk_by_id[r["chunk_id"]]
                    bid = int(chunk["book_id"])
                    if r.get("book_id") is not None and int(r["book_id"]) != bid:
                        raise IngestError(
                            f"chunk {r['chunk_id']}: embedding parquet book_id={r['book_id']} != chunks DB book_id={bid}"
                        )
                    meta = book_meta.get(bid)
                    if meta is None:
                        missing_books.append(bid)
                        continue
                    if meta.collection not in selected:
                        skipped_collection += 1
                        continue
                    selected_rows.append((r, chunk, meta))
                if missing_books:
                    raise IngestError(
                        f"{len(missing_books)} chunk(s) reference book_id(s) not in approved_books "
                        f"(e.g. {sorted(set(missing_books))[:5]}); refusing to ingest unapproved/mismatched books"
                    )
                if args.limit:
                    remaining = args.limit - processed_points
                    if len(selected_rows) > remaining:
                        selected_rows = selected_rows[:remaining]
                if not selected_rows:
                    if time.time() - last_log >= 5.0:
                        log(f"progress: rows_read={stream.examined}/{stream.total_rows} upserted={processed_points} "
                            f"skipped_collection={skipped_collection} elapsed={time.time() - t_start:.0f}s")
                        last_log = time.time()
                    continue

                sparse_embs: list[Any]
                if sparse_model is not None:
                    texts = [sparse_text_for(chunk, lean.text_cols) for _, chunk, _ in selected_rows]
                    sparse_embs = list(sparse_model.embed(texts, batch_size=min(256, len(texts))))
                    if len(sparse_embs) != len(selected_rows):
                        raise IngestError(
                            f"FastEmbed returned {len(sparse_embs)} sparse embeddings for {len(selected_rows)} texts"
                        )
                else:
                    sparse_embs = [None] * len(selected_rows)

                grouped: dict[str, list[Any]] = defaultdict(list)
                for (r, chunk, meta), sparse_emb in zip(selected_rows, sparse_embs):
                    cid = chunk["chunk_id"]
                    vector: dict[str, Any] = {DENSE_VECTOR_NAME: decode_dense(r["embedding"], cid)}
                    if sparse_emb is not None:
                        indices = sparse_emb.indices.tolist() if hasattr(sparse_emb.indices, "tolist") else list(sparse_emb.indices)
                        values = sparse_emb.values.tolist() if hasattr(sparse_emb.values, "tolist") else list(sparse_emb.values)
                        if indices:
                            vector[SPARSE_VECTOR_NAME] = models.SparseVector(
                                indices=[int(i) for i in indices], values=[float(v) for v in values]
                            )
                        else:
                            empty_sparse += 1
                    payload = build_payload(chunk, meta, r.get("token_count"))
                    grouped[meta.collection].append(
                        models.PointStruct(id=point_id_for(cid), vector=vector, payload=payload)
                    )
                for coll, points in grouped.items():
                    client.upsert(
                        collection_name=physical_collection_name(coll, args.collection_version, args.generation),
                        points=points, wait=True,
                    )
                    processed[coll] += len(points)
                    processed_points += len(points)

                now = time.time()
                if now - last_log >= 5.0 or (args.limit and processed_points >= args.limit):
                    rate = processed_points / max(now - t_start, 1e-9)
                    log(f"progress: rows_read={stream.examined}/{stream.total_rows} upserted={processed_points} "
                        f"({', '.join(f'{c}={processed[c]}' for c in collections)}) "
                        f"skipped_collection={skipped_collection} rate={rate:.1f} pts/s elapsed={now - t_start:.0f}s")
                    last_log = now
                if args.limit and processed_points >= args.limit:
                    break

            elapsed = time.time() - t_start
            rate = processed_points / max(elapsed, 1e-9)
            log(f"upsert finished: points={processed_points} "
                f"({', '.join(f'{c}={processed[c]}' for c in collections)}) "
                f"skipped_collection={skipped_collection} empty_sparse={empty_sparse} "
                f"rows_read={stream.examined}/{stream.total_rows} elapsed={elapsed:.1f}s rate={rate:.1f} pts/s")
            if processed_points == 0:
                log("WARNING: no points were upserted (check --collections, --limit and inputs)")

        if want_ingest or args.create or args.activate_alias:
            for coll in collections:
                phys = physical_collection_name(coll, args.collection_version, args.generation)
                ensure_alias(client, models, alias_name(coll, args.collection_version), phys, activate=args.activate_alias)

        if want_ingest:
            for coll in collections:
                phys = physical_collection_name(coll, args.collection_version, args.generation)
                try:
                    count = client.count(phys, exact=True).count
                    log(f"collection {phys}: point_count={count} upserted_this_run={processed[coll]}")
                except Exception as exc:
                    log(f"WARNING: could not count points in {phys}: {exc}")

        summary = {
            "collections": list(collections),
            "physical_collections": {c: physical_collection_name(c, args.collection_version, args.generation) for c in collections},
            "aliases": {c: alias_name(c, args.collection_version) for c in collections},
            "upserted": {c: processed[c] for c in collections},
            "upserted_total": sum(processed.values()),
            "skipped_collection": skipped_collection,
            "empty_sparse": empty_sparse,
            "elapsed_sec": round(time.time() - t_start, 1),
            "activate_alias": bool(args.activate_alias),
        }
        log("SUMMARY " + json.dumps(summary, ensure_ascii=False))
        return 0
    finally:
        if lean is not None:
            lean.close()
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_args(args)
        collections = parse_collections(args.collections)
        if args.dry_run:
            return run_dry_run(args, collections)
        return run_ingest(args, collections)
    except IngestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("ERROR: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        if os.environ.get("SHAMELA_DEBUG"):
            raise
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
