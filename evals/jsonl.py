"""Append-only JSONL files that survive a crash in the middle of a write."""

import json
import os
from pathlib import Path


def read(path: Path) -> list[str]:
    """Every complete entry. A last line that a crash cut off is ignored, unless it only lacks its line break.

    Splits on the line feed alone: `str.splitlines` would also split at characters that JSON leaves unescaped.
    """
    if not path.exists():
        return []
    *lines, last = path.read_bytes().split(b"\n")
    if _is_whole(last):
        lines.append(last)
    return [line.decode() for line in lines if line.strip()]


def _is_whole(line: bytes) -> bool:
    """Our entries are objects, and an object that was cut off is never valid JSON."""
    try:
        return isinstance(json.loads(line), dict)
    except ValueError:
        return False


def append(path: Path, line: str, *, durable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab+") as handle:
        size = handle.seek(0, os.SEEK_END)
        if size:
            handle.seek(size - 1)
            if handle.read(1) != b"\n":  # a crash left this, and it would spoil the new line too
                handle.seek(0)
                content = handle.read()
                complete = content.rfind(b"\n") + 1
                if _is_whole(content[complete:]):
                    handle.write(b"\n")
                else:
                    handle.truncate(complete)
        handle.write(line.encode() + b"\n")
        handle.flush()
        if durable:
            os.fsync(handle.fileno())
