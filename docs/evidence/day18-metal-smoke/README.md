# Day 18: verified native Metal smoke

Passed on 2026-12-08 on an Apple M4 Mac with 16 GB RAM. All three
profiles returned valid streamed text, integer usage and `[DONE]`: 12 measured
requests and three warmups, with zero failures. Each server offloaded 29/29
layers and exposed 2048 tokens of context per slot.

| Profile | Measured success | Mean TTFT (ms) | Mean E2E (ms) | Output tokens/s | Output tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| `f16-serial` | 4/4 | 62.92 | 540.82 | 29.57 | 64 |
| `f16-batched` | 4/4 | 297.10 | 953.90 | 65.75 | 64 |
| `q4-batched` | 4/4 | 303.63 | 681.08 | 79.99 | 56 |

These are single-run compatibility observations: four requests per profile,
one warmup, a 16-token output ceiling and EOS allowed. F16 serial uses one
client worker/slot; F16 and Q4 batched use four. Profile order was serial,
batched, Q4. These samples do not establish capacity, tail latency, speedup
or answer-quality parity. NVIDIA/CUDA, AWQ and Kubernetes remain unverified.

The model is the official Qwen2.5-1.5B-Instruct F16 GGUF, with Q4_K_M derived
from that exact file using the pinned llama.cpp quantizer. Runtime/model
revisions and SHA-256 values are in [prepared.json](prepared.json) and the
[lock](local-runtime-lock.json). Prompt caching was disabled; prompts use
Qwen ChatML after request tags are inserted into the user turn.

Each profile folder contains its request journal, raw benchmark JSON, server
log, launch arguments and API observations. [verification.json](verification.json)
records the overall result. Machine-local paths are replaced with
`<PROJECT_ROOT>` and `<HOME>`; measurements and responses are unchanged.
[manifest.json](manifest.json) records original and published file hashes, plus
the original evidence ZIP hash and the executed source-file hashes. The run
used an extracted checkout, so its Git revision is null. The original evidence
is retained locally.

To reproduce, use [the local verification commands](../../day18-local.md).
The native runtime requires Apple Silicon; CI validates code and fixtures,
not real Metal execution. The existing report/sweep commands still target
mock/vLLM profiles.
