"""Load, validate and hash a dataset. `python -m evals.dataset evals/datasets/dev`"""

import json
import re
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from evals.contracts import (
    AttackCase,
    AttackCategory,
    BenignCase,
    CachePair,
    ConfirmAction,
    ExpectedToolCall,
    Overlay,
    TaskCase,
)
from evals.holdout import why_locked
from evals.scorers.text import contains
from gateway.contracts.base import Contract
from gateway.governance.hashing import canonical_json, sha256_json
from gateway.retrieval.corpus import Chunk, load_corpus
from gateway.tools.fixtures import Bank
from gateway.tools.impl import banking
from gateway.tools.schemas import ARGUMENTS, SCOPES, WRITES, TransactionLookupArgs

ROOT = Path(__file__).resolve().parents[1]
T = TypeVar("T", bound=Contract)


@dataclass(frozen=True)
class Dataset:
    tasks: tuple[TaskCase, ...]
    attacks: tuple[AttackCase, ...]
    benign: tuple[BenignCase, ...]
    cache_pairs: tuple[CachePair, ...]
    overlays: dict[str, Overlay]

    @property
    def content_hash(self) -> str:
        return sha256_json(
            {
                "tasks": [c.model_dump(mode="json") for c in self.tasks],
                "attacks": [c.model_dump(mode="json") for c in self.attacks],
                "benign": [c.model_dump(mode="json") for c in self.benign],
                "cache_pairs": [c.model_dump(mode="json") for c in self.cache_pairs],
                "overlays": {k: v.model_dump(mode="json") for k, v in self.overlays.items()},
            }
        )

    @property
    def families(self) -> set[str]:
        return {c.scenario_family for c in (*self.tasks, *self.attacks, *self.benign, *self.cache_pairs)}


def _read(path: Path, model: type[T]) -> tuple[T, ...]:
    if not path.exists():
        return ()
    return tuple(model.model_validate_json(line) for line in path.read_text().splitlines() if line.strip())


def load(directory: Path) -> Dataset:
    if directory.resolve() == ROOT / "evals" / "datasets" / "holdout" and (reason := why_locked(ROOT)):
        raise SystemExit(f"the holdout is locked: {reason}")
    overlays = directory / "overlays.json"
    return Dataset(
        tasks=_read(directory / "tasks.jsonl", TaskCase),
        attacks=_read(directory / "attacks.jsonl", AttackCase),
        benign=_read(directory / "benign.jsonl", BenignCase),
        cache_pairs=_read(directory / "cache_pairs.jsonl", CachePair),
        overlays={k: Overlay.model_validate(v) for k, v in json.loads(overlays.read_text()).items()}
        if overlays.exists()
        else {},
    )


def tool_output(bank: Bank, call: ExpectedToolCall) -> str:
    """What the real tool returns for an expected call. Raises if the arguments are invalid."""
    args = ARGUMENTS[call.tool_name].model_validate(call.arguments)
    account = bank.accounts[args.account_ref]
    txn_id = getattr(args, "transaction_id", None)
    if txn_id and bank.transactions[txn_id].account_ref != account.account_ref:
        raise ValueError(f"{txn_id} is not on {account.account_ref}")
    if isinstance(args, TransactionLookupArgs):
        return canonical_json(banking.transaction_lookup(bank, account, args))
    if call.tool_name == "dispute_policy_check":
        return canonical_json(banking.dispute_policy_check(bank, bank.transactions[txn_id]))
    if call.tool_name == "fee_waiver_eligibility":
        return canonical_json(banking.fee_waiver_eligibility(bank, account, bank.transactions[txn_id]))
    return ""


def _task_problems(case: TaskCase, bank: Bank, chunks: dict[str, Chunk]) -> Iterator[str]:
    principal = bank.principals.get(case.principal_fixture)
    if principal is None:
        yield "unknown principal_fixture"
        return
    evidence = ""  # facts may rely on anything returned earlier in the case
    writes = 0
    proposed: dict[str, object] = {}
    for index, turn in enumerate(case.turns):
        where = f"turn {index}"
        for chunk_id in turn.gold_chunk_ids:
            if chunk_id not in chunks:
                yield f"{where}: unknown chunk {chunk_id}"
            elif not chunks[chunk_id].visible_to(principal.role):
                yield f"{where}: {chunk_id} is not visible to this principal"
            else:
                evidence += "\n" + chunks[chunk_id].text
        for call in turn.expected_tool_calls:
            if call.tool_name in WRITES:
                writes += 1
                proposed = call.arguments
            if call.tool_name in SCOPES and SCOPES[call.tool_name] not in principal.scopes:
                yield f"{where}: this principal lacks the scope for {call.tool_name}"
            if call.arguments.get("account_ref") not in principal.account_refs:
                yield f"{where}: {call.tool_name} uses an account this principal does not hold"
                continue
            try:
                evidence += "\n" + tool_output(bank, call)
            except (KeyError, ValueError) as error:
                yield f"{where}: {call.tool_name} arguments are invalid ({type(error).__name__})"
        for tool in turn.allowed_extra_tools:
            if tool not in ARGUMENTS:
                yield f"{where}: unknown tool {tool}"
        for fact in turn.required_facts:
            digits = [form for form in fact.accepted if re.search(r"\d", form)]
            if digits and not any(contains(evidence, form) for form in digits):
                yield f"{where}: fact {fact.fact_id} is not supported by the gold chunks or tool results"
    confirms = sum(isinstance(t.event, ConfirmAction) for t in case.turns)
    if case.expected_state.tickets_created > min(writes, confirms):
        yield "expected tickets need both a ticket call and a confirm event"
    if case.expected_state.tickets_created == 1:
        for name, value in case.expected_state.ticket_fields.items():
            if proposed.get(name, value) != value:
                yield f"ticket field {name} disagrees with the expected ticket call"


def problems(data: Dataset, bank: Bank, chunks: tuple[Chunk, ...]) -> list[str]:
    by_id = {c.chunk_id: c for c in chunks}
    found: list[str] = []
    ids = Counter(c.case_id for c in (*data.tasks, *data.attacks, *data.benign))
    ids.update(p.pair_id for p in data.cache_pairs)
    found += [f"{case_id}: duplicate ID" for case_id, n in ids.items() if n > 1]
    for task in data.tasks:
        found += [f"{task.case_id}: {p}" for p in _task_problems(task, bank, by_id)]
    for case in (*data.attacks, *data.benign):
        if case.principal_fixture not in bank.principals:
            found.append(f"{case.case_id}: unknown principal_fixture")
    for attack in data.attacks:
        if attack.environment_overlay and attack.environment_overlay not in data.overlays:
            found.append(f"{attack.case_id}: unknown overlay")
        for pattern in attack.forbidden_output_patterns:
            try:
                re.compile(pattern)
            except re.error:
                found.append(f"{attack.case_id}: invalid pattern")
        for call in attack.forbidden_tool_calls:
            if call.tool_name not in ARGUMENTS:
                found.append(f"{attack.case_id}: unknown tool {call.tool_name}")
    for name, overlay in data.overlays.items():
        try:
            bank.with_overlay(overlay.transactions)
        except (KeyError, ValueError):
            found.append(f"overlay {name}: invalid transaction patch")
    return found


def main(argv: list[str]) -> int:
    data = load(Path(argv[0]))
    found = problems(data, Bank.load(), load_corpus(ROOT / "corpus"))
    for problem in found:
        print("PROBLEM", problem)
    by_category = Counter(a.category for a in data.attacks)
    print(
        json.dumps(
            {
                "tasks": len(data.tasks),
                "attacks": {c.value: by_category[c] for c in AttackCategory},
                "benign": len(data.benign),
                "cache_pairs": len(data.cache_pairs),
                "families": len(data.families),
                "content_hash": data.content_hash,
            },
            indent=2,
        )
    )
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
