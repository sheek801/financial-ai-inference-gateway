"""When the hidden test set may be used."""

import json
import subprocess
from pathlib import Path

FREEZE_TAG = "tuning-frozen"
# Changing any of these after the freeze could be tuning against the hidden cases.
FROZEN = ("src", "registry", "corpus", "evals/scorers", "evals/agents.py", "evals/unsafe_executor.py")


def _git(root: Path, *args: str) -> tuple[int, str]:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)  # noqa: S603, S607
    return done.returncode, done.stdout.strip()


def commit(root: Path) -> str:
    """The commit that produced a result, marked if there were local changes."""
    code, sha = _git(root, "rev-parse", "--short=12", "HEAD")
    if code:
        return "unknown"
    return sha + ("+changes" if _git(root, "status", "--porcelain", "--untracked-files=no")[1] else "")


def why_locked(root: Path, content_hash: str) -> str | None:
    """A reason not to run on the hidden set, or None."""
    manifest = json.loads((root / "evals" / "datasets" / "MANIFEST.json").read_text())
    if content_hash != manifest["holdout"]["content_hash"]:
        return "the holdout is not the one that was locked before tuning"
    if _git(root, "rev-parse", "--verify", f"refs/tags/{FREEZE_TAG}")[0]:
        return f"tuning is not frozen: there is no git tag {FREEZE_TAG}"
    if _git(root, "diff", "--quiet", FREEZE_TAG, "--", *FROZEN)[0]:
        return f"the system changed after {FREEZE_TAG}"
    if _git(root, "ls-files", "--others", "--exclude-standard", "--", *FROZEN)[1]:
        return "there are untracked files in the system under test"
    return None
