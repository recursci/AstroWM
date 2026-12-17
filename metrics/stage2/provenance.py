"""Stable source identities and atomic, strict serialization for evaluation artifacts."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def canonical_hash(value) -> str:
    """Content identity, independent of dictionary insertion order; nonfinite values are errors."""
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False, default=_json_default).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def scorer_digest() -> str:
    """Hash the actual shipped Python implementation, not a version label or an old scorer path."""
    root = Path(__file__).resolve().parent
    files = {p.name: sha256(p) for p in sorted(root.glob("*.py"))}
    if not files:
        raise RuntimeError("no evaluation implementation found")
    return canonical_hash(files)


def _commit(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path: str | Path, payload) -> None:
    data = (json.dumps(payload, indent=4, ensure_ascii=False, allow_nan=False,
                       default=_json_default) + "\n").encode("utf-8")
    _commit(Path(path), lambda stream: stream.write(data))


def atomic_savez(path: str | Path, **arrays) -> None:
    arrays = {name: np.asarray(value) for name, value in arrays.items()}
    if any(value.dtype.hasobject for value in arrays.values()):
        raise ValueError("evaluation NPZ artifacts must not require pickle/object arrays")
    _commit(Path(path), lambda stream: np.savez_compressed(stream, **arrays))
