# Day 20: repeated local measurements

On the same Apple Silicon Mac used for Day 18, double-click
`verify-day20.command`. Keep the extracted Day 18 folder beside this folder;
the runner finds and verifies its cached server and model files. It does not
install tools, rebuild the runtime, download weights or start Kubernetes.
Close other heavy applications and leave the Mac connected to power.

To inspect the schedule without starting inference:

```bash
make local-study-plan
```

To use a cache in another location:

```bash
python3.12 scripts/local-study.py run --cache /path/to/.cache/local-inference
```

The dedicated Day 19 VM must be stopped. The runner checks its status and refuses
to collect Metal measurements while it is running. It never stops unrelated work.

## What runs

A pilot measures all three profiles at client concurrency 1 and 4. Its observed
times select one common count of 12 or 24 measured requests per run, before the
comparison starts. If the smallest plan cannot fit the remaining budget, the
runner stops and retains diagnostics. Pilot requests stay separate from results.

The comparison then runs each profile at concurrency 1, 2 and 4, three times:
27 runs. Profile and concurrency order rotate across repetitions. Each run has
four excluded warmups, the same seeded prompt/tag sequence, temperature 0 and a
64-token output length with EOS ignored. Every measured request must report
64 output tokens. Four client workers also run against the one-slot profile;
its queueing is part of that result.

The profiles retain Day 18's verified settings: F16 with one slot, F16 with four
slots, and derived Q4_K_M with four slots. Context remains 2048 tokens per slot,
threads and batching budgets are fixed, and prompt caching is disabled for each
request. The server seed is 42; the prompt-selection seed is also 42. Floating
point and batching differences can still change greedy answers.

At the end of their final server session, F16-batched and Q4-batched each
answer the same eight arithmetic and string tasks at concurrency 1, with EOS
allowed. Both answers, expected text and exact-match outcomes are retained. A mismatch is a result,
not an execution failure; reaching the token ceiling is flagged for review.

The collection budget is 15 minutes, with separate startup, case and request
limits, followed by bounded cleanup and ZIP export. Progress is printed after
every completion. Only the server process started by this run is cleaned up. A timeout or interrupt retains completed
requests and logs.

## Verify and retain

A successful run ends with `PASS:` and the path to a new evidence ZIP under
`results/`. Keep that ZIP for review before publishing performance claims. A
`FAIL:` archive contains diagnostics and any completed measurements; it is not
a comparison result. Existing result directories are never overwritten.

Artifacts include the frozen schedule, pilot, prompt mapping, per-request
journals, raw runs, server observations/logs, runtime/model/source hashes and
per-repetition summaries and paired answers. Parsed responses are retained; raw
wire-level SSE frames and server-reported cached-token counts are not. Throughput
includes thread startup, final drain and journal writes; request E2E ends at the terminal stream event before journaling.
Summaries retain the three run values and their median/minimum/maximum; they do
not pool run percentiles. Before/after process RSS snapshots are not peak memory
measurements or measurements of dedicated Metal GPU memory.

These are small, fixed-output, closed-loop measurements of configured profiles
on this Mac. Tail percentiles are descriptive; they do not establish production
capacity or general answer quality. One-slot versus four-slot profiles change
both scheduling and total KV capacity. Keep this study separate from CPU
Kubernetes, NVIDIA/vLLM and AWQ results. The [recorded run](evidence/day20-metal-study/README.md) completed on 2026-12-11:
27 timing runs, 324 measured requests and 16 successful answer checks.
