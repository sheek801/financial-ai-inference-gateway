# Team guide

How the models working on the Financial AI Inference Gateway divide the work. Read this first if you are a reviewer.
The full design is in `docs/ARCHITECTURE.md`; `CLAUDE.md` holds the detailed coding rules.

## Project in brief

- **Stack:** Python 3.11+, FastAPI, LangGraph, Pydantic v2, SQLite/JSONL
- **Test:** `pytest` (no network or keys needed)
- **Lint:** `ruff check .`, `ruff format --check .`, `lint-imports`
- **Boundaries:** tools run only through `gateway.tools.executor`; vendor SDKs are imported only in
  `gateway.providers`; identity comes only from authentication; text is sanitized before it enters history;
  state changes need a confirmed action; raw PII stays in memory; `gateway` never imports `evals`

These commands start working in Milestone 1, when `pyproject.toml` lands.

## Multi-Model Workflow
- Primary builder (Claude Opus 5.6): Implement features and coordinate reviews.
- Reviewer (Codex / GPT-6.3 Astra): Read-only adversarial reviews and edge-case checks; do not edit files unless asked.
- Security/Perf/Docs (Antigravity / Gemini 4 Neon): Security audits, performance passes, and docs/changelog updates.

## Edit rule

Only the primary builder edits core files directly. Delegated reviewers return prioritized findings or work
in their own worktree.

| Area | Paths | Who edits |
|---|---|---|
| Core | `src/`, `registry/`, `evals/` (except holdout), `tests/`, `pyproject.toml`, `CLAUDE.md`, `TEAM.md` | Primary builder |
| Holdout datasets | `evals/datasets/holdout/` | A reviewer, when asked, in their own worktree |
| Docs and changelog | `docs/`, `README.md`, `CHANGELOG.md` | Security/Perf/Docs, in their own worktree |

Work from a worktree is merged by the primary builder after reading the diff.

## Reporting findings

Order findings by priority, highest first. Each one needs:

1. **Priority**
   - **P0:** a security boundary fails, or a benchmark number would be false
   - **P1:** wrong behavior on a realistic input
   - **P2:** a robustness, performance or maintainability problem
   - **P3:** a suggestion
2. **Location:** file and line, or section heading for a design review
3. **Failure:** the specific input or state, and the wrong result it produces
4. **Fix:** the smallest change that resolves it

Say which findings you reproduced and which come from reading alone. If you find nothing at P0 or P1, say so
and list what you checked.

## Handling findings

- The primary builder answers every P0 and P1 as fixed, rejected with a reason, or deferred with an owner.
- A fixed P0 or P1 gets a regression test.
- The project owner settles disagreements between the builder and a reviewer.
- A milestone is not finished while a P0 is open.

## Rules for everyone

- Synthetic data only. Never paste credentials or real personal data into prompts, fixtures or recordings.
- Whoever tunes guardrails, routing or cache thresholds must not read the holdout datasets.
- Never report scripted-provider results as benchmark results.
