"""When the hidden test set may be used.

python -m evals.holdout   exits with 0 if nothing that affects results has changed since tuning was frozen
"""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FREEZE_TAG = "tuning-frozen"
_MANIFEST = "evals/datasets/MANIFEST.json"
# Everything that decides a result. Recordings, published reports and the hidden cases arrive after the
# freeze.
FROZEN = (
    "src",
    "registry",
    "corpus",
    "pyproject.toml",
    "evals",
    ":(exclude)evals/recordings",
    ":(exclude)evals/published",
    ":(exclude)evals/results",
    ":(exclude)evals/datasets/holdout",
)


def _git(root: Path, *args: str) -> tuple[int, str]:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)  # noqa: S603, S607
    return done.returncode, done.stdout.strip()


def commit(root: Path) -> str:
    """The commit that produced a result, marked if there were local changes to anything that affects it."""
    code, sha = _git(root, "rev-parse", "--short=12", "HEAD")
    if code:
        return "unknown"
    return sha + ("+changes" if _git(root, "status", "--porcelain", "--", *FROZEN)[1] else "")


def harness_hash(root: Path) -> str:
    """The code that decides which requests are sent. Scoring and reporting may change without a new
    recording."""
    names = (
        "agents",
        "configs",
        "contracts",
        "dataset",
        "jsonl",
        "ledger",
        "providers",
        "run_benchmark",
        "unsafe_executor",
    )
    digest = hashlib.sha256()
    for name in names:
        digest.update((root / "evals" / f"{name}.py").read_bytes() + b"\0")
    return digest.hexdigest()


def why_changed(root: Path) -> str | None:
    if _git(root, "rev-parse", "--verify", f"refs/tags/{FREEZE_TAG}")[0]:
        return f"tuning is not frozen: there is no git tag {FREEZE_TAG}"
    if _git(root, "diff", "--quiet", FREEZE_TAG, "--", *FROZEN)[0]:
        return f"the system changed after {FREEZE_TAG}"
    if _git(root, "ls-files", "--others", "--exclude-standard", "--", *FROZEN)[1]:
        return "there are untracked files in the system under test"
    return None


def why_locked(root: Path) -> str | None:
    """A reason not to open the hidden set, or None. Checked before any hidden case is read."""
    return why_changed(root)


def expected_hash(root: Path) -> str:
    """From the frozen commit, so that editing the file afterwards changes nothing."""
    code, text = _git(root, "show", f"{FREEZE_TAG}:{_MANIFEST}")
    return "" if code else json.loads(text)["holdout"]["content_hash"]


if __name__ == "__main__":
    reason = why_changed(ROOT)
    print(reason or f"nothing changed since {FREEZE_TAG}")
    raise SystemExit(1 if reason else 0)
