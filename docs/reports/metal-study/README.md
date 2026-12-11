# Local Metal study

Qwen2.5-1.5B on an Apple M4 with 16 GB RAM, using llama.cpp.

![Throughput and latency by client concurrency](charts.svg)

Points are medians of three runs; whiskers show the observed minimum and maximum.
Each run used 12 measured requests after four warmups, with 64 output tokens per
request. The full comparison contains 324 measured requests and 108 excluded warmups.

| Profile at concurrency 4 | Output tokens/s | Observed range |
| --- | ---: | ---: |
| f16-serial | 31.99 | 29.76–32.02 |
| f16-batched | 99.25 | 98.24–102.47 |
| q4-batched | 190.58 | 190.53–195.54 |

At concurrency 4, F16 batching delivered 3.10× the serial profile’s median
throughput; Q4_K_M delivered another 1.92× over batched F16. At concurrency 1,
F16 batching gave no throughput gain: 30.94 versus 31.80 tokens/s. At concurrency
2, its median run-level p95 E2E latency was slightly higher: 4139 versus 4036 ms.

Both formats matched all eight toy answers. Those tasks do not establish general
quality parity. The session started on battery at 74%, with uncontrolled power
and thermals; this small fixed-output workload includes client scheduling and
journal overhead. These are local Metal results, separate from CPU Kubernetes
and the unverified NVIDIA/vLLM, AWQ and GPU Kubernetes paths.

Download [report.html](report.html) and open it locally for all metrics, raw
repetition values and paired answers. [CSV](results.csv) ·
[Validation record](validation.json) ·
[Raw evidence](../../evidence/day20-metal-study/README.md) ·
[Reproduce](../../day21-report.md)

The report checks the published file hashes and recomputes the saved measurements.
The manifest is unsigned; these checks establish consistency, not independent
authentication of the original private archive.
