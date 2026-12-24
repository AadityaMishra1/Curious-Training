"""Safe, pickle-free `dbm` memoization for trajectory tokenization.

Caching token IDs and loss masks keyed by `(corpus_sha256, tokenizer_sha256,
query_tokens)` avoids repeated single-threaded CPU tokenization across runs
while keeping downstream window enumeration byte-identical.

Storage uses packed binary arrays inside stdlib `dbm` (never `pickle` or
`shelve`), so reading a shared cache file cannot execute arbitrary code.
"""

from __future__ import annotations

import atexit
import dbm
import hashlib
from array import array
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any


def cache_key(
    *, teacher_pool_sha256: str, tokenizer_sha256: str, query_tokens: int
) -> str:
    """Return a filename-safe SHA-256 identity for one tokenization corpus."""
    if not teacher_pool_sha256 or not tokenizer_sha256 or query_tokens <= 0:
        raise ValueError("window cache key needs a pool, a tokenizer and a size")
    return hashlib.sha256(
        f"{teacher_pool_sha256}|{tokenizer_sha256}|{query_tokens}".encode()
    ).hexdigest()


def _pack(ids: Sequence[int], mask: Sequence[bool]) -> bytes:
    body = array("i", list(ids)).tobytes()
    return len(body).to_bytes(8, "big") + body + bytes(
        1 if value else 0 for value in mask
    )


def _unpack(blob: bytes) -> tuple[list[int], list[bool]]:
    size = int.from_bytes(blob[:8], "big")
    ids = array("i")
    ids.frombytes(blob[8 : 8 + size])
    return list(ids), [value == 1 for value in blob[8 + size :]]


def cached_tokenize(
    tokenize: Callable[[Any], tuple[Sequence[int], Sequence[bool]]],
    *,
    cache_dir: str | Path,
    key: str,
) -> Callable[[Any], tuple[list[int], list[bool]]]:
    """Return ``tokenize`` memoized on disk, per presentation identity."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    store = dbm.open(str(root / f"p5-tokenize-{key}"), "c")
    open_stores = [store]

    def close() -> None:
        while open_stores:
            open_stores.pop().close()

    atexit.register(close)

    def call(presentation: Any) -> tuple[list[int], list[bool]]:
        identity = str(presentation.identity).encode()
        blob = store.get(identity) if open_stores else None
        if blob is not None:
            return _unpack(blob)
        ids, mask = tokenize(presentation)
        if open_stores:
            store[identity] = _pack(ids, mask)
        return list(ids), list(mask)

    call.close = close  # type: ignore[attr-defined]
    return call
