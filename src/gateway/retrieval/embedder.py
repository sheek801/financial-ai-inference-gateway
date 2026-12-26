"""Local sentence embeddings. `python -m gateway.retrieval.embedder` downloads the pinned model once (67 MB).

Nothing here calls an API, and a running gateway never touches the network for it.
"""

import hashlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

Vectors = NDArray[np.float32]


class Embedder(Protocol):
    model: str
    revision: str

    def embed(self, texts: Sequence[str]) -> Vectors:
        """One unit-length row per text."""
        ...


class ModelMissing(RuntimeError):
    pass


def _open(model: str, model_dir: Path, *, download: bool) -> Any:
    from fastembed import TextEmbedding

    if not download and not any(model_dir.rglob("*.onnx")):
        raise ModelMissing("run: python -m gateway.retrieval.embedder")
    return TextEmbedding(model, cache_dir=str(model_dir), local_files_only=not download)


def _fingerprint(engine: Any) -> str:
    """Hash of every file the engine loads. Tokenizer settings change the vectors as much as weights do."""
    digest = hashlib.sha256()
    for path in sorted(p for p in Path(engine.model._model_dir).iterdir() if p.is_file()):
        digest.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


class LocalEmbedder:
    def __init__(self, model: str, revision: str, model_dir: Path) -> None:
        self.model, self.revision = model, revision
        self._engine = _open(model, model_dir, download=False)
        if _fingerprint(self._engine) != revision:
            raise RuntimeError(f"{model} on disk is not the version this release was calibrated with")

    def embed(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        return np.asarray(list(self._engine.embed(list(texts))), dtype=np.float32)


class HashEmbedder:
    """Bag of hashed words. Fast and deterministic, for tests. It has no sense of meaning."""

    model, revision = "hash", "1"

    def embed(self, texts: Sequence[str]) -> Vectors:
        from gateway.retrieval.bm25 import tokenize

        rows = np.zeros((len(texts), 512), dtype=np.float32)
        for row, text in zip(rows, texts, strict=True):
            for word in tokenize(text):
                row[int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % 512] += 1
            row /= np.linalg.norm(row) or 1
        return rows


if __name__ == "__main__":
    from gateway.settings import Settings

    name = sys.argv[1] if len(sys.argv) > 1 else "BAAI/bge-small-en-v1.5"
    print(name, _fingerprint(_open(name, Settings.from_env().model_dir, download=True)))
