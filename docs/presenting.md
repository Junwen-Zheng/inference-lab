# Presenting Inference Lab

## Project description

Inference Lab measures streaming model latency, throughput and client drops,
compares F16 and Q4 profiles on Apple Metal, and verifies CPU model serving
through Kubernetes. Saved request journals feed reproducible reports and CI
checks. The [technical writeup](results.md) links each result to its evidence.

Suggested CV bullet:

> Built an inference-serving benchmark with request-level journals and reproducible reports; measured 31.99 to 190.58 output tokens/s across serial F16 and batched Q4 profiles on Apple M4, and verified streamed completions through a separate local CPU Kubernetes Service.

The throughput figures are medians of three closed-loop runs at client
concurrency 4, with fixed 64-token outputs. The README records the
[estimated effort split and AI assistance](../README.md#development).

## Short demo

1. Open the [writeup](results.md) and explain the three profiles and controls.
2. Run `make study-check` from a complete checkout. It recomputes the saved
   results and checks all 14 generated artifacts without serving a model.
3. Open the saved [closed-loop HTML](reports/metal-study/report.html) and
   [arrival-rate HTML](reports/metal-offered/report.html) locally. Show both
   response latency and rejected arrivals.
4. Show the Kubernetes [Service](evidence/day19-kubernetes-cpu/20-service.log),
   [client results](evidence/day19-kubernetes-cpu/client-result.json) and
   [cleanup](evidence/day19-kubernetes-cpu/32-cleanup-namespace.log).

Explain why a saturated closed-loop client differs from scheduled arrivals,
why zero HTTP failures can coexist with rejected work, and why stricter latency
targets can select a slower point. Discuss the battery and short-window limits.
NVIDIA/vLLM, AWQ and GPU Kubernetes execution remain unverified; the measured
performance is native Metal, while the Kubernetes check used CPU.

For commands and expected outputs, use the [reproduction guide](reproducing.md).
