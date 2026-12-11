# Fixed-rate arrivals

The existing benchmark is closed-loop: a worker sends another request when its
previous request finishes. The offered-load runner schedules arrivals at a
chosen rate independently of completions. It prepares the next overload
experiment; no new inference measurements are included in this increment.

Inspect the default schedule without contacting a server:

```bash
make offered-plan
```

For a synthetic protocol check from a complete checkout:

```bash
make offered-smoke
```

That starts and stops a temporary mock HTTP server and saves
`results/offered-smoke.json`. It requires loopback socket permission. CI runs it
on Python 3.10 and 3.12; offline unit tests exercise scheduling without sockets.
Choose another output path when repeating it:

```bash
PYTHONPATH=src python3 scripts/offered-smoke.py --output results/offered-smoke-2.json
```

With `make mock` running in a separate terminal, `make offered-load` uses
`configs/offered-load.json`: 24 arrivals at 2 requests/s, with at most four
unfinished requests. Existing output files are refused. Adjust `OFFERED_CONFIG`
and `OFFERED_OUTPUT` for a separate run.

Arrival `i` is planned at `i / rate` within the half-open `N / rate` window.
When the scheduler falls behind, it marks older due arrivals as missed and
considers only the newest due slot. It does not send a catch-up burst. When the
inflight limit is full, it records a client-side rejection without sending HTTP.
These rejections and scheduler misses are separate from server/request failures.

Every planned arrival has a record. Admitted records retain planned time, actual
worker start, lateness, completion and the streamed result. Arrival-relative
TTFT and E2E include lateness; client request latency starts at the worker's
request call. Warmups, health checks and prompt preparation precede timing.
Offered/admitted request rates use the planned window. Admitted token throughput
uses the full measured duration including final drain. The artifact has a
separate `offered_load` schema and is not input to the old closed-loop reports.
The SLO fields in `admitted_summary` use request-call latency; arrival-relative
latencies are reported separately.
`drain_s` is elapsed time beyond the planned window, including any scheduler
overrun as well as outstanding request completion.

Count, rate, inflight, request timeout and scheduling-window limits bound the
workload. They are not a hard whole-process deadline: DNS/connect handling and
running Python threads can outlast the scheduling window. This is an initial
load-generation tool, not evidence of production capacity. Keep synthetic checks
separate from the recorded Metal study and CPU Kubernetes evidence.
