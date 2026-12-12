# Inference Lab

Open-model inference benchmarks for batching, quantisation and Kubernetes serving.
Built around a streaming client, repeatable workloads and saved request-level results.

## Results

Qwen2.5-1.5B on an Apple M4, 16 GB RAM, using llama.cpp with Metal:

| Profile | Output tokens/s | TTFT p50 | E2E p50 |
| --- | ---: | ---: | ---: |
| F16, one slot | 31.99 | 6029 ms | 7984 ms |
| F16, four slots | 99.25 | 309 ms | 2527 ms |
| Q4_K_M, four slots | 190.58 | 283 ms | 1343 ms |

Client concurrency 4; median of three runs with 12 requests each and 64 output
tokens per request. The session started on battery power at 74%. All 324 measured requests across concurrency 1, 2 and 4
completed. F16 and Q4 each passed eight small answer checks. These are local,
fixed-output measurements; the answer checks do not establish general quality
parity. [Full results and raw evidence](docs/evidence/day20-metal-study/README.md).

A separate [arrival-rate report](docs/reports/metal-offered/README.md) covers
27 cases: 209 successful responses, 43 client rejections and zero request failures.
It ran on battery; short arrival windows do not establish sustained capacity.

CPU model serving through a Kubernetes Service was also
[verified locally](docs/evidence/day19-kubernetes-cpu/README.md). NVIDIA/vLLM,
AWQ and GPU Kubernetes execution remain unverified.

## Run

Python 3.10+ and Make:

```bash
make unit
make study-check
```

See [report reproduction](docs/reproducing.md) for the saved-data checks and outputs.

On Apple Silicon, `verify-day20.command` repeats the study using the existing
Day 18 model cache. See [local setup](docs/day18-local.md) and
[study commands](docs/day20-study.md).

## Documentation

- [Study report](docs/reports/metal-study/README.md) and [latency targets](docs/reports/metal-study/slo/README.md)
- [Benchmark commands and metrics](docs/benchmarking.md), [fixed-rate loads](docs/day24-offered-load.md) and [Metal arrival probe](docs/day25-metal-offered.md)
- [Repeated sweeps and reports](docs/sweeps.md)
- [Docker serving](docs/local-serving.md) and [Kubernetes profiles](docs/kubernetes.md)
- [Prometheus monitoring](docs/monitoring.md)
- [Technical writeup](docs/results.md) and [presentation guide](docs/presenting.md)

## Development

My estimate of overall project effort is 80% personal work and 20% AI assistance.
This is a self-reported effort estimate, not a code-authorship measurement. I set
the project direction, ran the local experiments and published the work; AI
assisted with code generation, tests, troubleshooting and documentation.

MIT licensed. Model weights and runtime components retain their own licences.
