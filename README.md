<img src="assets/icon.svg" width="64" height="64" alt="">

# fin-agent-gateway

A gateway for an AI agent that handles simulated retail-banking support, plus a benchmark that measures what its
protections and routing actually achieve. All customers, accounts and policies are synthetic.

**Status:** Milestone 1 of 4. There are no benchmark results yet.

| Works now | Planned |
|---|---|
| Multi-turn agent with four banking tools and cited policy search | M2: injection screening, output checks, hybrid search |
| Session ownership, PII removal, tool authorization, confirmed writes | M3: model router and semantic cache |
| Versioned registry with SHA-256 hashes, one audit record per request | M4: benchmark on a hidden test set |
| Eval harness with recording, replay and a spending limit | |

## Try it

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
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
- Injection screening and answer checking arrive in Milestone 2. Until then, tool authorization and confirmation are the
  only protection against a manipulated model.
- One process only: session locks and the PII vault are in memory.

The design, tradeoffs and milestone checklists are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
