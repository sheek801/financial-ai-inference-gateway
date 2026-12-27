import os
import secrets
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Self

from gateway.governance.hashing import sha256_json, sha256_text

_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    registry_dir: Path = _ROOT / "registry"
    corpus_dir: Path = _ROOT / "corpus"
    release_id: str = "r007"
    model_dir: Path = _ROOT / ".models"

    @classmethod
    def from_env(cls) -> Self:
        return cls(
            data_dir=Path(os.environ.get("GATEWAY_DATA_DIR", _ROOT / "var")),
            release_id=os.environ.get("GATEWAY_RELEASE", "r007"),
            model_dir=Path(os.environ.get("GATEWAY_MODEL_DIR", _ROOT / ".models")),
        )

    def hash_key(self) -> bytes:
        """Key for hashing guessable values. Kept outside the database it protects."""
        path = self.data_dir / "hash.key"
        if not path.exists():
            self.data_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(secrets.token_bytes(32))
        return path.read_bytes()


def app_version() -> str:
    """Package version plus a hash of the source, because code changes behavior too."""
    package = Path(__file__).parent
    files = [p for kind in ("*.py", "*.json") for p in package.rglob(kind)]  # the bank's data is JSON
    sources = {str(p.relative_to(package)): sha256_text(p.read_text()) for p in files}
    return f"{version('fin-agent-gateway')}+{sha256_json(sources)[:12]}"
