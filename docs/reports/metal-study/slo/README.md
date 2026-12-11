# Latency targets

These example policies use the saved Metal measurements. A configuration passes
only when every one of its three runs meets both p95 bounds with zero errors.
Selection favours the highest minimum observed output tokens/s, then the median.

| TTFT / E2E target | Passing configurations | Selected point | Minimum tokens/s | Median tokens/s |
| --- | ---: | --- | ---: | ---: |
| 500 / 5000 ms | 7 / 9 | q4-batched, concurrency 4 | 190.53 | 190.58 |
| 100 / 1500 ms | 1 / 9 | q4-batched, concurrency 1 | 77.91 | 79.53 |

With the tighter targets, concurrency 1 is the only qualifying point. The faster
Q4 runs at concurrency 4 miss the TTFT target. Request goodput is recomputed for
each policy and remains separate from the run-level p95 gate.

- Default: [HTML](default/report.html) · [CSV](default/results.csv) · [JSON](default/analysis.json)
- Tight: [HTML](tight/report.html) · [CSV](tight/results.csv) · [JSON](tight/analysis.json)

Download the HTML and open it locally for all nine configurations and rejection
reasons. CSV and JSON retain all three repetition values. An unmatched policy
returns no selected point; it does not select a failing configuration.

This is an observed operating point among nine tested configurations, not a
production capacity estimate or SLO guarantee. Each run used 12 closed-loop
requests with fixed 64-token outputs. The host started on battery at 74%; power
and thermals were uncontrolled. The eight paired toy answers do not establish
general quality parity. NVIDIA/vLLM, AWQ and GPU Kubernetes remain unverified.

[Reproduce](../../../day22-slo.md) · [Study report](../README.md) ·
[Raw evidence](../../../evidence/day20-metal-study/README.md)
