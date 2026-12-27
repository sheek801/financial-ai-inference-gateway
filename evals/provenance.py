"""Ties a set of recordings to the system that made them.

A request looks the same after a change to routing, a guardrail or a price. Without this, a resumed run could
pass off old answers as the work of a new version.
"""

import json
import uuid
from importlib.metadata import version
from pathlib import Path
from typing import Any

from evals import holdout
from evals.agents import World
from evals.dataset import ROOT
from gateway.governance.hashing import sha256_json
from gateway.settings import app_version


class WrongSystem(RuntimeError):
    pass


def system(world: World, dataset_hash: str) -> dict[str, Any]:
    release = world.release
    return {
        "dataset_hash": dataset_hash,
        "release_id": release.release_id,
        "prompt_hash": release.prompt_hash,
        "policy_hash": release.policy_hash,
        "model_config_hash": release.model_config_hash,
        "corpus_hash": release.corpus_hash,
        "tool_schema_hash": release.tool_schema_hash,
        "retrieval_index_hash": release.retrieval_index_hash,
        "pricing_id": release.prices.pricing_id,
        "app_version": app_version(),
        "bank_hash": _bank_hash(world),
        "harness_hash": holdout.harness_hash(ROOT),
    }


def _bank_hash(world: World) -> str:
    bank = world.bank
    people = [
        [p.principal_id, p.role.value, sorted(p.account_refs), sorted(p.scopes)]
        for _, p in sorted(bank.principals.items())
    ]
    records = [repr(row) for table in (bank.accounts, bank.transactions) for _, row in sorted(table.items())]
    return sha256_json([bank.as_of.isoformat(), people, records])


def verify(directory: Path, current: dict[str, Any], *, live: dict[str, Any] | None) -> dict[str, Any]:
    """`live` describes a paid run: its provider and workers. The first live run saves it for the later
    ones."""
    path = directory / "manifest.json"
    if not path.exists():
        if any(directory.rglob("rep*.jsonl")):
            raise WrongSystem(f"{directory} has recordings but no manifest, so their origin is unknown")
        if live is None:
            return current
        directory.mkdir(parents=True, exist_ok=True)
        # The ID links payments in the ledger to this set of recordings, and not to one that was moved away.
        saved_id = {"recording_id": uuid.uuid4().hex}
        path.write_text(json.dumps(current | live | saved_id, indent=2) + "\n")
    saved: dict[str, Any] = json.loads(path.read_text())
    expected = current | (live or {})
    if changed := sorted(name for name, value in expected.items() if saved.get(name) != value):
        raise WrongSystem(
            f"{directory} was recorded by a different system ({', '.join(changed)} changed). "
            "Move that folder away to record again; what it cost still counts."
        )
    return saved


def live_details(provider: str, workers: int) -> dict[str, Any]:
    return {"provider": provider, "workers": workers, "anthropic_sdk": version("anthropic")}
