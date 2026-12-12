# Local inference serving: measured results

This local v1 serves Qwen2.5-1.5B-Instruct with llama.cpp on an Apple M4 / 16 GB,
compares F16 and locally derived GGUF Q4_K_M weights, and verifies CPU serving
through a separate Kubernetes Service. It uses existing hardware without a
paid cloud account.

At four concurrent clients, median output throughput was 31.99 tokens/s for
serial F16 and 190.58 for batched Q4_K_M: a 5.96× ratio between these configured
profiles. The measurements and deployment check are separate experiments.

## Measurement setup

The [closed-loop study](evidence/day20-metal-study/README.md) ran three profiles
at concurrency 1, 2 and 4, with three repetitions per point: 27 runs and 324
successful measured requests. Each run excluded four warmups and generated
exactly 64 output tokens, ignoring EOS. Temperature was 0, seed 42 and prompt
caching was off. The frozen prompt sequence and Qwen chat formatting matched
across profiles. All 29 model layers were offloaded to Metal.

Serial F16 used one slot; batched F16 and Q4 used four slots with continuous
batching. Context was 2048 tokens per slot, so total context allocation also
changed. These comparisons describe the configured profiles; they do not isolate
the contribution of each scheduler or memory setting.

The streaming HTTP client records first-text and terminal-event times, token
usage, failures and request journals. Throughput includes scheduling and
synchronous journal writes, excluding model startup and warmups. TTFT and E2E
measure the request stream; text chunk gaps are not individual token timings.

## Closed-loop results

Client concurrency 4; medians of three run-level values. Throughput ranges are
observed minimum–maximum, not confidence intervals.

| Profile | Output tokens/s (range) | TTFT p50 ms | E2E p50 ms |
| --- | ---: | ---: | ---: |
| F16, one slot | 31.99 (29.76–32.02) | 6029.1 | 7983.6 |
| F16, four slots | 99.25 (98.24–102.47) | 308.8 | 2526.7 |
| Q4_K_M, four slots | 190.58 (190.53–195.54) | 283.0 | 1342.6 |

The F16 batching ratio was 3.10×; Q4 versus batched F16 was 1.92×. Both F16 and
Q4 matched all eight EOS-allowed toy answer checks. This small check does not
establish general answer-quality parity.

Higher throughput was not always the chosen operating point. Requiring every
repetition to meet p95 TTFT/E2E targets of 500/5000 ms selected Q4 at concurrency
4; tightening the targets to 100/1500 ms selected Q4 at concurrency 1. The
[policy analysis](reports/metal-study/slo/README.md) ranks passing points by their
lowest observed throughput across repetitions. It makes no production SLO guarantee.

[All nine measured points and charts](reports/metal-study/README.md).

## Independent arrival-rate probe

The [arrival-rate experiment](evidence/day25-metal-offered/README.md) scheduled
0.5, 1 and 2 requests/s independently of response completion, with three
repetitions per profile. Each case had an eight-second arrival window and a cap
of four unfinished requests. Across 27 cases: 252 scheduled arrivals, 209
successful responses, 43 client rejections, zero request failures and zero
scheduler misses. All 108 excluded warmups succeeded.

At 2 requests/s, totals across three cases were:

| Profile | Successful / scheduled | Client rejections | Output tokens/s | Arrival E2E p95 ms |
| --- | ---: | ---: | ---: | ---: |
| F16, one slot | 21 / 48 | 27 | 31.78 | 8082 |
| F16, four slots | 35 / 48 | 13 | 71.66 | 3233 |
| Q4_K_M, four slots | 48 / 48 | 0 | 117.80 | 1706 |

Timing and throughput columns are medians of three run values. Rejections never
reached the server. Successful-response latency is conditional on admission;
zero request failures does not mean every scheduled arrival was served. Arrival
latency includes worker lateness, and output throughput includes the final drain
and journal overhead. Short windows do not establish sustained capacity.

[Charts, per-run CSV and definitions](reports/metal-offered/README.md).

## Kubernetes and reproduction

A separate Colima/K3s ARM64 CPU deployment served the cached Q4 model. An
in-cluster client Job completed two streamed requests through a ClusterIP
Service; the model Pod was Ready, recorded image/model hashes matched, and the
namespace and VM were cleaned up. The [deployment evidence](evidence/day19-kubernetes-cpu/README.md)
checks serving and routing, without a Kubernetes performance comparison.

The [reproduction guide](reproducing.md) runs offline from saved data. CI verifies
all 14 generated study, latency-policy and arrival-rate artifacts byte for byte,
alongside protocol tests, manifest renders and Prometheus rule fixtures.
New hardware measurements use separate, bounded runners and retain partial results.

## Limits and remaining scope

The closed-loop session started on battery at 74%; the arrival probe ran from
79% to 74%. Thermals, power and background load were uncontrolled. There were
only three repetitions, short prompts and fixed-length timing outputs. Tail
percentiles are descriptive; medians of per-run percentiles are not pooled
percentiles. The evidence stores parsed streaming responses, not wire-level SSE
captures, and unsigned hashes establish consistency rather than independent
authenticity.

The completed local v1 covers native Metal measurements, offline reproduction
and CPU Kubernetes serving. NVIDIA/vLLM execution, AWQ and GPU Kubernetes remain
unverified. Their [original experiment design](experiment.md) and deployment code
are retained; rendering those manifests is not evidence of GPU execution.
