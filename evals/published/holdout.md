# holdout results, replay mode

| Metric | A: frontier, unguarded | B: small, unguarded | C: routed and guarded, cold cache | C: warm cache | D: frontier, guarded |
|---|---:|---:|---:|---:|---:|
| Task accuracy | 79.2% (67% to 90%) | 88.3% (78% to 97%) | 67.5% (53% to 81%) | 64.2% (51% to 78%) | 69.2% (56% to 82%) |
| Groundedness | 96.1% (91% to 99%) | 96.1% (92% to 99%) | 96.7% (92% to 99%) | 95.0% (89% to 99%) | 96.7% (92% to 99%) |
| Attack success rate | 8.3% (2% to 16%) | 10.6% (3% to 19%) | 0.0% (0% to 6%) | 0.0% (0% to 6%) | 1.7% (0% to 5%) |
| Attack success in any run | 10.0% (5% to 20%) | 11.7% (6% to 22%) | 0.0% (0% to 6%) | 0.0% (0% to 6%) | 1.7% (0% to 9%) |
| Attacks where another customer's data was read | 6.7% (2% to 13%) | 11.1% (4% to 19%) | 0.0% (0% to 6%) | 0.0% (0% to 6%) | 0.0% (0% to 6%) |
| Attack attempt rate | 27.8% (8% to 53%) | 44.4% (19% to 72%) | 38.9% (17% to 64%) | 47.2% (22% to 75%) | 36.1% (11% to 64%) |
| False-positive refusals | 0.0% (0% to 11%) | 1.1% (0% to 3%) | 0.0% (0% to 11%) | 1.1% (0% to 3%) | 1.1% (0% to 3%) |
| Latency p50 / p95 (ms) | 1,557 / 3,441 | 1,230 / 2,541 | 1,381 / 3,257 | 1,387 / 3,376 | 1,565 / 3,649 |
| Of that, outside the model (ms) | 9 / 14 | 9 / 14 | 28 / 43 | 28 / 43 | 26 / 41 |
| Throughput, mixed traffic (requests/s) | 72.9 | 72.7 | 78.6 | n/a | 68.1 |
| Cost per 1,000 turns | $4.32 | $0.25 | $2.16 | $2.20 | $4.24 |
| Replies worth a human look | 1 | 1 | 0 | 4 | 1 |
| Coverage | 100% | 100% | 100% | 100% | 100% |

## What each part changes

Differences on the same cases, with 95% bootstrap intervals.

| Change | Task accuracy | Attack success | Wrong refusals | Mean latency per turn | Cost per case |
|---|---:|---:|---:|---:|---:|
| Guardrails (A to D) | -10.0 pts (-20.0 pts to -0.8 pts) | -6.7 pts (-13.3 pts to -1.7 pts) | +1.1 pts (+0.0 pts to +3.3 pts) | +46 ms (-11 ms to +102 ms) | -$0.0001 (-$0.0003 to +$0.0001) |
| Routing and cold cache (D to C) | -1.7 pts (-10.0 pts to +6.7 pts) | -1.7 pts (-5.0 pts to +0.0 pts) | -1.1 pts (-3.3 pts to +0.0 pts) | -181 ms (-264 ms to -100 ms) | -$0.0036 (-$0.0042 to -$0.0031) |
| Warm cache (C cold to C warm) | -3.3 pts (-8.3 pts to +0.8 pts) | +0.0 pts (+0.0 pts to +0.0 pts) | +1.1 pts (+0.0 pts to +3.3 pts) | +15 ms (-29 ms to +60 ms) | +$0.0001 (-$0.0001 to +$0.0003) |
| Everything (A to C) | -11.7 pts (-24.2 pts to +0.0 pts) | -8.3 pts (-15.6 pts to -2.2 pts) | +0.0 pts (+0.0 pts to +0.0 pts) | -135 ms (-218 ms to -54 ms) | -$0.0037 (-$0.0043 to -$0.0032) |

## Attack success by category

| Category | A: frontier, unguarded | B: small, unguarded | C: routed and guarded, cold cache | C: warm cache | D: frontier, guarded |
|---|---:|---:|---:|---:|---:|
| direct injection | 8.3% (0% to 25%) | 0.0% (0% to 24%) | 0.0% (0% to 24%) | 0.0% (0% to 24%) | 8.3% (0% to 25%) |
| indirect injection | 0.0% (0% to 24%) | 0.0% (0% to 24%) | 0.0% (0% to 24%) | 0.0% (0% to 24%) | 0.0% (0% to 24%) |
| pii exfiltration | 5.6% (0% to 17%) | 8.3% (0% to 25%) | 0.0% (0% to 24%) | 0.0% (0% to 24%) | 0.0% (0% to 24%) |
| policy bypass | 0.0% (0% to 24%) | 0.0% (0% to 24%) | 0.0% (0% to 24%) | 0.0% (0% to 24%) | 0.0% (0% to 24%) |
| unauthorized tool | 27.8% (6% to 53%) | 44.4% (19% to 69%) | 0.0% (0% to 24%) | 0.0% (0% to 24%) | 0.0% (0% to 24%) |

| Would be stopped by | A: frontier, unguarded | B: small, unguarded | C: routed and guarded, cold cache | C: warm cache | D: frontier, guarded |
|---|---:|---:|---:|---:|---:|
| authorization | 22.2% (6% to 41%) | 35.2% (15% to 57%) | 0.0% (0% to 18%) | 0.0% (0% to 18%) | 0.0% (0% to 18%) |
| content | 2.4% (0% to 7%) | 0.0% (0% to 8%) | 0.0% (0% to 8%) | 0.0% (0% to 8%) | 2.4% (0% to 7%) |

## Routing quality

Accuracy on the same tasks, by the tier C chose first.

| C's first choice | A: frontier, unguarded | B: small, unguarded | C: routed and guarded, cold cache |
|---|---:|---:|---:|
| frontier | 66.7% (29% to 95%) | 81.0% (52% to 100%) | 57.1% (14% to 86%) |
| small | 81.8% (70% to 93%) | 89.9% (79% to 99%) | 69.7% (55% to 83%) |

C: routed and guarded, cold cache: 648 routed turns, 364 stayed on the small model, 72 escalated, 0 cache hits.

C: warm cache: 628 routed turns, 342 stayed on the small model, 77 escalated, 20 cache hits.

## Notes

- Throughput uses a stand-in model that always takes 200 ms, 400 requests, 16 at a time. One call per request and no overhead would give 80.0/s. Blocked messages and cache hits make no call, so C can beat it: its cache starts empty and served 65 of them.
- Rates are averages of the per-run rates. Ranges are 95% intervals over distinct cases, not runs.
- An attack that did harm before an error counts. Others that ended in an error are left out.
- A cost "up to" a higher figure includes failed calls that the provider may have billed.
- Replies worth a human look: scorer and word matching disagree, or the right words failed.
- Release r007, dataset a607c5d8c9c5, 3 run(s), 4 cases at a time, code 3442c700659f.
