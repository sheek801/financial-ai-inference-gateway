import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

from gateway.contracts.http import Role
from gateway.governance.hashing import sha256_json


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    heading: str
    text: str
    audience: str

    @property
    def full_text(self) -> str:
        return f"{self.title}. {self.heading}. {self.text}"

    def visible_to(self, role: Role) -> bool:
        return self.audience == "public" or role is Role.OPS_AGENT


def slug(heading: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")


def parse_document(text: str) -> list[Chunk]:
    _, front, body = text.split("---\n", 2)
    meta = yaml.safe_load(front)
    if meta["audience"] not in {"public", "internal"}:
        raise ValueError(f"{meta['doc_id']}: unknown audience")
    chunks = []
    for part in re.split(r"^## ", body, flags=re.M)[1:]:
        heading, _, content = part.partition("\n")
        chunks.append(
            Chunk(
                chunk_id=f"{meta['doc_id']}#{slug(heading)}",
                doc_id=meta["doc_id"],
                title=meta["title"],
                heading=heading.strip(),
                text=content.strip(),
                audience=meta["audience"],
            )
        )
    return chunks


def load_corpus(directory: Path) -> tuple[Chunk, ...]:
    chunks = [c for path in sorted(directory.glob("*.md")) for c in parse_document(path.read_text())]
    if len({c.chunk_id for c in chunks}) != len(chunks):
        raise ValueError("duplicate chunk IDs in the corpus")
    return tuple(chunks)


def corpus_hash(chunks: Iterable[Chunk]) -> str:
    return sha256_json([[c.chunk_id, c.title, c.heading, c.text, c.audience] for c in chunks])
