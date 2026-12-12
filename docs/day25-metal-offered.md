# Metal arrival-rate probe

Day 25 collects fixed-rate requests on the existing Apple Silicon Mac. It reuses
the verified Day 18 runtime, F16 weights and derived Q4_K_M weights. There are no
downloads, builds, cloud accounts or VM starts. The [verified run](evidence/day25-metal-offered/README.md)
completed all 27 cases on battery: 209 successful completions, 43 client
rejections, zero request failures and 108 successful warmups.

Connect the charger if available, close other inference jobs, and double-click
`verify-day25.command` from a complete checkout. In the supplied ZIP,
`RUN-DAY-25.command` runs the included complete source; `DAY-25-UPLOAD` contains
only the GitHub changes. Keep the extracted package beside the existing
`DAY-18-LOCAL` folder. Results are written outside the upload folder.

From a terminal in a complete checkout:

```bash
make local-offered-plan
make local-offered-study
```

`plan` validates and prints the frozen design without opening sockets or reading
model weights. For a cache in another location:

```bash
python3 scripts/local-offered-study.py run --cache /path/to/.cache/local-inference
```

The campaign runs all three profiles at 0.5, 1 and 2 requests/s, three times each.
Every case has an eight-second arrival window: 4, 8 or 16 scheduled requests,
with at most four unfinished requests. That is 27 cases, 252 scheduled arrivals
and 108 warmups. Profiles and rate order rotate between repetitions. Each rate
uses the same seeded prompts and tags across profiles and repetitions. Outputs
are fixed at 64 tokens with EOS ignored; prompt caching is disabled. Four
warmups precede each measured case.

The launcher checks cached file hashes and model/runtime observations.
It records power before and after every case, prints progress, journals completed
requests, and saves each finished artifact. Case and overall watchdogs stop only
the owned server; ordinary errors and interruption export partial diagnostics.
The collection budget is 15 minutes, with bounded cleanup/export afterward.
It cannot guarantee recovery after a machine crash or forced process kill.

A completed probe may contain client inflight rejections or scheduler misses.
Those are measured outcomes. HTTP failures, invalid fixed-output responses,
watchdog expiry or a case with no successful response stop the campaign. Battery
power and unavailable power readings are recorded limitations and do not stop
collection. Case summaries retain both observed power endpoints; snapshots do
not prove the source was constant between checks. A PASS means collection and checks completed, not that a profile
met a latency target or served every arrival.

The printed ZIP contains the frozen plan, raw arrivals, request journals, server
logs, host metadata, progress, hashes and cleanup evidence. Send it for review
before publishing new numbers. Raw artifacts can contain local paths; review
them before public upload. The GitHub patch contains no generated results.

Offered/admitted rates use the eight-second window; output token throughput
includes final drain. Arrival-relative latency includes scheduler/worker
lateness; request latency starts at the HTTP call. Journal flush/fsync occupies
the worker after the request call and contributes to inflight occupancy and full
drain duration. See [arrival accounting](day24-offered-load.md).

These short windows probe overload and client admission, not steady-state
capacity. Keep per-repetition results: small samples cannot support stable tail
latency or production SLO claims. Recorded power states do not control thermals or
background load. Do not merge these artifacts with the historical closed-loop
study or CPU Kubernetes results. NVIDIA/vLLM, AWQ and GPU Kubernetes remain
unverified.
