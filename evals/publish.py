"""Copy a finished holdout report into the repository and put its main table in the README.

python -m evals.publish evals/results/holdout-replay.json

The report is not trusted: the benchmark is replayed from its recordings first, and must give the same
numbers.
"""

import json
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from evals.dataset import ROOT
from evals.report import headline, to_markdown

START, END = "<!-- benchmark:start -->", "<!-- benchmark:end -->"


def replay(source: Path, repeats: int) -> dict[str, Any]:
    from evals.run_benchmark import main

    with tempfile.TemporaryDirectory() as work:
        arguments = ["--mode", "replay", "--dataset", "holdout", "--repeats", str(repeats)]
        if main([*arguments, "--out", work, "--check", str(source)]):
            raise SystemExit("not publishing: a replay of the recordings gives different numbers")
        return json.loads((Path(work) / "holdout-replay.json").read_text())


def publish(source: Path, root: Path = ROOT, again: Callable[[Path, int], dict[str, Any]] = replay) -> Path:
    claimed = json.loads(source.read_text())
    if claimed["dataset"] != "holdout" or claimed["why_not_benchmark"]:
        raise SystemExit("not publishing: " + " ".join(claimed["why_not_benchmark"] or ["not the holdout"]))
    report = again(source, claimed["repeats"])
    if not report["is_benchmark"]:
        raise SystemExit("not publishing: " + " ".join(report["why_not_benchmark"]))
    if report["commit"].endswith("+changes") or report["commit"] == "unknown":
        raise SystemExit("not publishing: the report was made from uncommitted code")
    readme = root / "README.md"
    before, found, rest = readme.read_text().partition(START)
    _, closed, after = rest.partition(END)
    if not (found and closed):
        raise SystemExit("README.md has no benchmark section")

    target = root / "evals" / "published" / f"{report['dataset']}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")
    target.with_suffix(".md").write_text(to_markdown(report))
    link = target.relative_to(root)
    table = "\n".join(headline(report))
    note = (
        f"Averages over {report['repeats']} live runs on the hidden test set, with 95% intervals over "
        f"distinct cases. Every number comes from [{link}]({link}); "
        f"[the full report]({link.with_suffix('.md')}) adds comparisons and limits."
    )
    readme.write_text(f"{before}{START}\n{table}\n{note}\n{END}{after}")
    return target


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(f"published {publish(Path(sys.argv[1]))}")
