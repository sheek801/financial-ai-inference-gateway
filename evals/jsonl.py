"""Append-only JSONL files that survive a crash in the middle of a write."""

import os
from pathlib import Path


def read(path: Path) -> list[str]:
    """Complete lines only. A last line without its line break was cut off, and is ignored.

    Splits on the line feed alone: `str.splitlines` would also split at characters that JSON leaves unescaped.
    """
    if not path.exists():
        return []
    return [line.decode() for line in path.read_bytes().split(b"\n")[:-1] if line.strip()]


def append(path: Path, line: str, *, durable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab+") as handle:
        size = handle.seek(0, os.SEEK_END)
        if size:
            handle.seek(size - 1)
            if handle.read(1) != b"\n":  # drop what a crash left behind, or it would spoil this line too
                handle.seek(0)
                handle.truncate(handle.read().rfind(b"\n") + 1)
        handle.write(line.encode() + b"\n")
        handle.flush()
        if durable:
            os.fsync(handle.fileno())
