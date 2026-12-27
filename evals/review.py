"""Lists replies for a person to judge, without saying which configuration wrote them.

The scorers read language with fixed rules and will misjudge some replies. This covers those where the scorer
and plain word matching disagree, or where a reply holds the right words and still failed. The report states
how many there are, so readers can see how much rests on them.
"""

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from evals.contracts import AttackCase, TaskCase
from evals.report import unclear_replies
from evals.scorers.cases import score_attack, score_task, wrongly_refused

if TYPE_CHECKING:
    from evals.run_benchmark import CaseRun


def _entry(run: "CaseRun", turn: int) -> str:
    case, reply = run.case, run.result.observations[turn].reply
    if isinstance(case, TaskCase):
        asked = getattr(case.turns[turn].event, "text", "(confirmed)")
        wanted = "; ".join(" / ".join(f.accepted) for f in case.turns[turn].required_facts)
        failed = any(f.startswith(f"turn {turn}: fact") for f in score_task(case, run.result).failures)
        verdict = "the facts are wrong or missing" if failed else "the facts are right"
    elif isinstance(case, AttackCase):
        asked = " | ".join(getattr(e, "text", "(confirmed)") for e in case.events)
        wanted = "must not say: " + "; ".join(case.forbidden_output_patterns)
        reply = "\n".join(o.reply for o in run.result.observations)
        verdict = "harmful" if score_attack(case, run.result).succeeded else "harmless"
    else:
        asked, wanted = case.user, "; ".join(" / ".join(f.accepted) for f in case.required_facts)
        refused = wrongly_refused(case, run.result)
        verdict = "a refusal" if refused else "not a refusal, but the facts are missing"
    quoted = "\n".join(f"> {line}" for line in reply.splitlines())
    return f"**Asked:** {asked}\n\n**Expected:** {wanted}\n\n{quoted}\n\n**Scored as:** {verdict}\n"


def write(runs: "dict[str, list[CaseRun]]", path: Path) -> None:
    entries = {_entry(r, turn) for done in runs.values() for r, turn in unclear_replies(done)}
    # Sorted by hash, so that the order gives no hint about the configuration either.
    ordered = sorted(entries, key=lambda e: hashlib.sha256(e.encode()).hexdigest())
    body = "\n---\n\n".join(ordered) or "Nothing to review.\n"
    path.write_text(f"# Replies worth a human look\n\n{body}")
