"""API keys for the simulated users. `python -m gateway.api.auth` creates one key per user."""

import hashlib
import json
import os
import secrets
from pathlib import Path
from typing import Self

from gateway.contracts.http import Principal
from gateway.errors import GatewayError
from gateway.tools.fixtures import Bank


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class ApiKeys:
    """Stores only key hashes. The keys are random, so a plain hash is enough."""

    def __init__(self, principals_by_digest: dict[str, str], bank: Bank) -> None:
        self._ids = principals_by_digest
        self._bank = bank

    @classmethod
    def from_file(cls, path: Path, bank: Bank) -> Self:
        if not path.exists():
            raise RuntimeError(f"{path} does not exist. Create keys with: python -m gateway.api.auth")
        return cls(json.loads(path.read_text()), bank)

    def authenticate(self, header: str | None) -> Principal:
        scheme, _, key = (header or "").partition(" ")
        principal_id = self._ids.get(_digest(key)) if scheme.lower() == "bearer" and key else None
        if principal_id is None:
            raise GatewayError("unauthenticated", 401)
        return self._bank.principals[principal_id]


def main() -> None:
    from gateway.settings import Settings

    path = Settings.from_env().data_dir / "api_keys.json"
    if path.exists():
        raise SystemExit(f"{path} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = {principal_id: f"jnp_{secrets.token_urlsafe(24)}" for principal_id in Bank.load().principals}
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump({_digest(key): principal_id for principal_id, key in keys.items()}, handle)
    print("Keys for the simulated users. They are shown once.")
    for principal_id, key in keys.items():
        print(f"  {principal_id}  {key}")


if __name__ == "__main__":
    main()
