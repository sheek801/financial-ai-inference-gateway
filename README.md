<img src="assets/icon.svg" width="64" height="64" alt="">

# fin-agent-gateway

A gateway for an AI agent that handles simulated retail-banking support, plus a benchmark that measures what its
protections and routing actually achieve. All customers, accounts and policies are synthetic.

**Status:** Milestones 1 to 3 of 4. There are no benchmark results yet, and no live model has been used so far.

| Works now | Planned |
|---|---|
| Multi-turn agent with four banking tools and hybrid policy search | M4: benchmark on a hidden test set |
| Session ownership, PII removal, tool authorization, confirmed writes | |
| Injection screening, and output checks with one rewrite | |
| Risk-aware model router, and a semantic cache for general policy questions | |
| Adapters for Anthropic, OpenAI and OpenAI-compatible local servers | |
| Versioned registry with SHA-256 hashes, one audit record per request | |
| Eval harness with recording, replay and a spending limit | |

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

## Known limits

- PII detection is based on formats. It does not find names or street addresses.
- Injection screening misses some attacks by design. Tool authorization and confirmation are what limit the damage.
- Answer checks cover amounts, dates, percentages and time limits, not every kind of false statement.
- The cache only serves general policy questions asked first in a conversation, so expect a low hit rate.
- The OpenAI-compatible adapter has not been run against a real server yet.
- One process only: session locks and the PII vault are in memory.

The design, tradeoffs and milestone checklists are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
