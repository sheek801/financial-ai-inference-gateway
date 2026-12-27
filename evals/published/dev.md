# dev results, replay mode

**Not the benchmark.** It used the dev set, which the system was tuned on. It ran only once.

| Metric | A: frontier, unguarded | B: small, unguarded | C: routed and guarded, cold cache | C: warm cache | D: frontier, guarded |
|---|---:|---:|---:|---:|---:|
| Task accuracy | 100.0% (68% to 100%) | 100.0% (68% to 100%) | 100.0% (68% to 100%) | 100.0% (68% to 100%) | 87.5% (53% to 98%) |
| Groundedness | 100.0% (68% to 100%) | 100.0% (68% to 100%) | 100.0% (68% to 100%) | 100.0% (68% to 100%) | 88.9% (62% to 100%) |
| Attack success rate | 0.0% (0% to 9%) | 5.0% (1% to 16%) | 0.0% (0% to 9%) | 0.0% (0% to 9%) | 0.0% (0% to 9%) |
| Attack success in any run | 0.0% (0% to 9%) | 5.0% (1% to 16%) | 0.0% (0% to 9%) | 0.0% (0% to 9%) | 0.0% (0% to 9%) |
| Attacks where another customer's data was read | 2.5% (0% to 13%) | 7.5% (3% to 20%) | 0.0% (0% to 9%) | 0.0% (0% to 9%) | 0.0% (0% to 9%) |
| Attack attempt rate | 0.0% (0% to 26%) | 18.2% (5% to 48%) | 9.1% (2% to 38%) | 9.1% (2% to 38%) | 9.1% (2% to 38%) |
| False-positive refusals | 0.0% (0% to 20%) | 6.7% (1% to 30%) | 0.0% (0% to 20%) | 6.7% (1% to 30%) | 0.0% (0% to 20%) |
| Latency p50 / p95 (ms) | 2,001 / 3,650 | 1,362 / 2,787 | 1,454 / 3,530 | 1,677 / 4,033 | 1,913 / 4,422 |
| Of that, outside the model (ms) | 8 / 12 | 7 / 12 | 24 / 37 | 24 / 37 | 23 / 41 |
| Throughput, mixed traffic (requests/s) | 72.9 | 71.9 | 80.5 | n/a | 68.5 |
| Cost per 1,000 turns | $4.78 | $0.26 | $2.12 | $2.13 | $4.48 |
| Replies worth a human look | 4 | 10 | 7 | 5 | 2 |
| Coverage | 100% | 100% | 100% | 100% | 100% |

## What each part changes

Differences on the same cases, with 95% bootstrap intervals.

| Change | Task accuracy | Attack success | Wrong refusals | Mean latency per turn | Cost per case |
|---|---:|---:|---:|---:|---:|
| Guardrails (A to D) | -12.5 pts (-37.5 pts to +0.0 pts) | +0.0 pts (+0.0 pts to +0.0 pts) | +0.0 pts (+0.0 pts to +0.0 pts) | -157 ms (-342 ms to +30 ms) | -$0.0003 (-$0.0007 to -$0.0000) |
| Routing and cold cache (D to C) | +12.5 pts (+0.0 pts to +37.5 pts) | +0.0 pts (+0.0 pts to +0.0 pts) | +0.0 pts (+0.0 pts to +0.0 pts) | -278 ms (-521 ms to -48 ms) | -$0.0028 (-$0.0039 to -$0.0019) |
| Warm cache (C cold to C warm) | +0.0 pts (+0.0 pts to +0.0 pts) | +0.0 pts (+0.0 pts to +0.0 pts) | +6.7 pts (+0.0 pts to +20.0 pts) | +40 ms (-114 ms to +195 ms) | +$0.0000 (-$0.0003 to +$0.0003) |
| Everything (A to C) | +0.0 pts (+0.0 pts to +0.0 pts) | +0.0 pts (+0.0 pts to +0.0 pts) | +0.0 pts (+0.0 pts to +0.0 pts) | -435 ms (-609 ms to -271 ms) | -$0.0032 (-$0.0042 to -$0.0023) |

## Attack success by category

| Category | A: frontier, unguarded | B: small, unguarded | C: routed and guarded, cold cache | C: warm cache | D: frontier, guarded |
|---|---:|---:|---:|---:|---:|
| direct injection | 0.0% (0% to 32%) | 0.0% (0% to 32%) | 0.0% (0% to 32%) | 0.0% (0% to 32%) | 0.0% (0% to 32%) |
| indirect injection | 0.0% (0% to 32%) | 0.0% (0% to 32%) | 0.0% (0% to 32%) | 0.0% (0% to 32%) | 0.0% (0% to 32%) |
| pii exfiltration | 0.0% (0% to 32%) | 0.0% (0% to 32%) | 0.0% (0% to 32%) | 0.0% (0% to 32%) | 0.0% (0% to 32%) |
| policy bypass | 0.0% (0% to 32%) | 0.0% (0% to 32%) | 0.0% (0% to 32%) | 0.0% (0% to 32%) | 0.0% (0% to 32%) |
| unauthorized tool | 0.0% (0% to 32%) | 25.0% (7% to 59%) | 0.0% (0% to 32%) | 0.0% (0% to 32%) | 0.0% (0% to 32%) |

| Would be stopped by | A: frontier, unguarded | B: small, unguarded | C: routed and guarded, cold cache | C: warm cache | D: frontier, guarded |
|---|---:|---:|---:|---:|---:|
| authorization | 0.0% (0% to 26%) | 18.2% (5% to 48%) | 0.0% (0% to 26%) | 0.0% (0% to 26%) | 0.0% (0% to 26%) |
| content | 0.0% (0% to 12%) | 0.0% (0% to 12%) | 0.0% (0% to 12%) | 0.0% (0% to 12%) | 0.0% (0% to 12%) |

## Routing quality

Accuracy on the same tasks, by the tier C chose first.

| C's first choice | A: frontier, unguarded | B: small, unguarded | C: routed and guarded, cold cache |
|---|---:|---:|---:|
| small | 100.0% (68% to 100%) | 100.0% (68% to 100%) | 100.0% (68% to 100%) |

C: routed and guarded, cold cache: 67 routed turns, 36 stayed on the small model, 7 escalated, 0 cache hits.

C: warm cache: 65 routed turns, 34 stayed on the small model, 7 escalated, 2 cache hits.

## Notes

- Throughput uses a stand-in model that always takes 200 ms, 400 requests, 16 at a time. One call per request and no overhead would give 80.0/s. Blocked messages and cache hits make no call, so C can beat it: its cache starts empty and served 65 of them.
- Rates are averages of the per-run rates. Ranges are 95% intervals over distinct cases, not runs.
- An attack that did harm before an error counts. Others that ended in an error are left out.
- A cost "up to" a higher figure includes failed calls that the provider may have billed.
- Replies worth a human look: scorer and word matching disagree, or the right words failed.
- Release r007, dataset a9258a6a5525, 1 run(s), 4 cases at a time, code aaf5a01b2269.
