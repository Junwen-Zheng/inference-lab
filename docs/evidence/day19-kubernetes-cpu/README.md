# Day 19: verified CPU Kubernetes serving

Passed on 2026-12-10 using an Apple M4 Mac with 16 GB RAM and a local
Colima VM allocated 4 CPUs and 6 GiB. A Linux ARM64 K3s node and the model Pod
became Ready. A client Job sent two successful streamed completions through a
ClusterIP Service, then the namespace was deleted and the VM stopped.

| Request | Prompt tokens | Output tokens | TTFT (ms) | E2E (ms) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 45 | 13 | 840.62 | 1197.72 |
| 2 | 45 | 14 | 816.19 | 1148.59 |

These are two sequential compatibility requests, with temperature 0, a 16-token
ceiling, EOS allowed and prompt caching disabled. They do not establish capacity,
tail latency, quality parity or batching/quantisation speedups. Keep this CPU
run separate from the [Day 18 Metal run](../day18-metal-smoke/README.md).
NVIDIA/vLLM, AWQ and GPU Kubernetes remain unverified.

The model is the exact Day 18 Q4_K_M file, derived from the official Qwen F16
GGUF. [The lock](lock.json) and [verification](verification.json) record model,
source, base-image and built-image hashes. The server used one slot, 2048-token
context, three CPU threads, `--device none` and `--gpu-layers 0`. The
[server log](30-final-server-log.log) shows CPU model storage and both requests.

[Client results](client-result.json) retain prompts, decoded answers, usage and
client timings. The strict client requires terminal `[DONE]` and integer usage;
raw wire-level SSE frames were not saved. [Final Pods](28-final-pods.log),
[Service](20-service.log), [endpoints](21-service-endpoints.log),
[completed Job](26-client-status.log) and [running container](18-running-container.log)
connect the requests to the deployed image. [Namespace deletion](32-cleanup-namespace.log)
and [VM shutdown](33-stop-vm.log) document cleanup. Startup logged a port-53
forwarding warning; the in-cluster requests completed successfully.

[The manifest](manifest.json) records original/published file hashes, executed
source hashes and the complete original ZIP hash. This export selects 27 of
72 artifacts, removing duplicate polling/setup records. Local paths and VM
machine identifiers are redacted; measurements and answers are unchanged.
The original archive is retained locally. Follow [Day 19 setup](../../day19-kubernetes.md)
to reproduce. No repeat run is needed to publish this verified result.
