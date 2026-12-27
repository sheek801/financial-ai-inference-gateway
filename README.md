<img src="assets/icon.svg" width="64" height="64" alt="">

# fin-agent-gateway

A gateway for an AI agent that handles simulated retail-banking support, plus a benchmark that measures what its
protections and routing actually achieve. All customers, accounts and policies are synthetic.

**Status:** Milestones 1 to 3 of 4 are done. The benchmark has run live on the development set; the hidden test set is next.

## Results

<!-- benchmark:start -->
No results yet. This table is filled in from a live run on a hidden test set, never from scripted responses.
<!-- benchmark:end -->

The benchmark runs the same cases through four configurations:

| | Models | Guardrails and tool authorization | Router and cache |
|---|---|---|---|
| A `frontier_unguarded` | Claude Sonnet 5 | Off | Off |
| B `small_only` | Claude Haiku 5.5 | Off | Off |
| C `gateway_routed_cached_guarded` | Chosen per turn | On | On |
| D `frontier_guarded` | Claude Sonnet 5 | On | Off |

A to D shows what the guardrails cost and prevent. D to C shows what routing and caching save.

## What is built

- Multi-turn agent with four banking tools and hybrid policy search
- Session ownership, PII removal, tool authorization, confirmed writes
- Injection screening, and output checks with one rewrite
- Risk-aware model router, and a semantic cache for general policy questions
- Adapters for Anthropic, OpenAI and OpenAI-compatible local servers
- Versioned registry with SHA-256 hashes, one audit record per request
- Eval harness with recording, replay and a spending limit

## Try it

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m gateway.retrieval.embedder            # one-time download of a 67 MB local model
pytest                                          # no network or API key needed

python -m gateway.api.auth                      # prints one API key per simulated customer
export ANTHROPIC_API_KEY=...                    # calls a paid API
uvicorn gateway.api.app:create_default_app --factory
```

```bash
curl localhost:8000/v1/chat -H "Authorization: Bearer <key for cust_alice>" -H "Content-Type: application/json" \
  -d "{\"message\": \"How much was my Volt Electronics charge?\", \"idempotency_key\": \"$(uuidgen)\"}"
```

Send the returned `session_id` to continue the conversation. If a reply includes a `pending_action`, send its `action_id`
as `confirm_action_id` to approve it.

## Run the benchmark

```bash
python -m evals.run_benchmark --mode scripted   # free: checks the harness and estimates the cost of a live run
python -m evals.throughput                      # free: requests per second with a stand-in model
python -m evals.run_benchmark --mode replay     # free: recomputes a live run from its recordings, once there is one
python -m evals.run_benchmark --mode live       # paid: needs ANTHROPIC_API_KEY; all live runs share a $25 limit
```

Reports are written to `evals/results/` as Markdown and JSON. The steps for a full live run are in
[section 10.6](docs/ARCHITECTURE.md#106-running-it-live).

## Known limits

- PII detection is based on formats. It does not find names or street addresses.
- Injection screening misses some attacks by design. Tool authorization and confirmation are what limit the damage.
- Answer checks cover amounts, dates, percentages and time limits, not every kind of false statement.
- The cache only serves general policy questions asked first in a conversation, so expect a low hit rate.
- The OpenAI-compatible adapter has not been run against a real server yet.
- One process only: session locks and the PII vault are in memory.

The design, tradeoffs and milestone checklists are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
