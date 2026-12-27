# Financial AI Inference Gateway

A gateway and evaluation platform for an AI agent that handles simulated retail-banking operations.
All customers, accounts, transactions and policies are synthetic. Never add real customer data.

The Python package keeps its first name, `fin-agent-gateway`. Do not rename it: recordings are tied to a hash of the code.

**Status:** Milestones 1 to 3 are built. Milestone 4 is done: the holdout ran 3 times, and `evals/published/holdout.md` holds the result. Never push the
`holdout/v1` or `holdout-run` branches. `docs/ARCHITECTURE.md` holds the design and the milestone checklists.

## Stack

- Python 3.11+ (develop on 3.13; CI runs 3.11 and 3.13)
- FastAPI, LangGraph, Pydantic v2
- SQLite for sessions, audit, semantic cache and tool state; JSONL for audit export and benchmark artifacts
- `rank-bm25` plus `fastembed` (local ONNX embeddings) for retrieval
- `anthropic` and `openai` SDKs; the OpenAI adapter also serves local OpenAI-compatible endpoints such as Ollama

## Commands

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m gateway.retrieval.embedder   # once: downloads the local embedding model (free, 67 MB)
pytest                          # unit and integration tests; no network, no API keys
ruff check . && ruff format --check .
lint-imports                    # enforces the architecture boundaries below

python -m evals.dataset evals/datasets/dev    # validate a dataset
python -m evals.run_benchmark --mode scripted # check the harness and estimate live cost; not a benchmark
python -m evals.throughput                    # requests per second with a stand-in model
python -m evals.retrieval                     # compare BM25, embeddings and hybrid on dev
python -m evals.calibrate                     # router and cache key against labeled dev examples
python -m evals.run_benchmark --mode replay   # recompute metrics from recorded responses
python -m evals.run_benchmark --mode live     # paid; see docs/ARCHITECTURE.md section 10.6 for the order of steps
```

Before calling work done, run `pytest`, `ruff check .`, `ruff format --check .` and `lint-imports`.

## Architecture boundaries

These hold regardless of what the model outputs. `lint-imports` checks the import rules.

1. **One path to tools.** Only `gateway.tools.executor` may import tool implementations. Every call goes
   through schema validation, authorization, and audit there. The exceptions are `evals.dataset`, which
   checks answer keys, and `evals.unsafe_executor`, which runs the unguarded baselines and must stay unreachable from
   the HTTP API.
2. **One path to models.** Only `gateway.providers` may import a vendor SDK.
3. **Identity comes from authentication.** Never take a customer, role or account permission from a
   message, a model output, or the request body.
4. **Sanitize before the graph.** LangGraph saves its input before the first node runs, so PII is tokenized before
   the graph is invoked. Compile the turn subgraph with `checkpointer=False`; the default saves rejected drafts.
   Never rewrite an earlier turn; current Claude models can reject the request.
5. **State changes need a confirmed action** whose argument hash matches what the user was shown. Consuming the
   action, writing the ticket and writing its audit row happen in one transaction.
6. **Raw PII stays in the in-memory vault.** It never reaches a provider, checkpoint, cache, log, error or audit row.
   Only the harness's unguarded baselines are exempt, and only because all data is synthetic.
7. **Shared answers never see a customer.** A cacheable answer is written without customer context, and a cache hit needs an
   equal question signature, never similarity alone.
8. **`gateway` never imports `evals`.** The eval scorers must not reuse the gateway's own guardrail checks.

## Conventions

- Money is integer cents in tools and `Decimal` for USD cost. Never `float`.
- Tools and evals use an injected clock, ID generator and seed. No `datetime.now()` or unseeded randomness.
- A published file in `registry/` is immutable. To change it, add a new version and update the release.
- The pinned corpus must screen clean. A flagged policy document switches off tickets for everyone who asks about it.
- Unit tests use the scripted provider. Its results are never reported as benchmark numbers.
- In replay mode, a missing recording is an error. Never fall through to a live call.
- The runtime models are `claude-sonnet-5` and `claude-haiku-5-5` with thinking off. Do not use Opus at runtime.
- No live API calls before Milestone 4; use scripted responses. Live spending is capped at $25 for all runs together,
  with 2 repeats of A to D if 3 would exceed it.
- Do not read the `holdout/v1` branch or tune against `evals/datasets/holdout/`. Use `evals/datasets/dev/`.

## Multi-Model Workflow
- Primary builder (Claude Opus 5.6): Implement features and coordinate reviews.
- Reviewer (Codex / GPT-6.3 Astra): Read-only adversarial reviews and edge-case checks; do not edit files unless asked.
- Security/Perf/Docs (Antigravity / Gemini 4 Neon): Security audits, performance passes, and docs/changelog updates.
- When calling `delegate_task` for Codex / GPT-6.3 Astra, always pass `options: [{"id": "reasoningEffort", "value": "high"}]` (use `"xhigh"` only when stuck on a hard bug).
- When calling `delegate_task` for Antigravity / Gemini 4 Neon, explicitly pass its reasoning/effort option at medium/high for audits and medium for docs/scaffolding.

Only the primary builder edits core files directly. Delegated reviewers return prioritized findings or
work in their own worktree. See `TEAM.md` for what counts as core and how findings are handed over.
