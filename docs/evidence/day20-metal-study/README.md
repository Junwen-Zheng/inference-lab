# Metal study

Measured on 11 December 2026: Qwen2.5-1.5B-Instruct, llama.cpp, Apple M4 / 16 GB. All 29 layers used Metal. Serial uses one slot; batched profiles use four with continuous batching.

Each cell has three repetitions of 12 requests, plus four excluded warmups. Six pilots selected the shared sample count. All 324 measured requests succeeded: 64 output tokens, EOS ignored, temperature 0, seed 42, prompt cache off.

Run-level medians; parentheses give throughput minimum–maximum.

| Profile | Concurrency | TTFT p50 ms | E2E p50 ms | Output tokens/s (range) |
|---|---:|---:|---:|---:|
| f16-serial | 1 | 62.3 | 1990.0 | 31.80 (30.83–32.17) |
| f16-serial | 2 | 2052.1 | 3988.7 | 32.02 (31.42–32.17) |
| f16-serial | 4 | 6029.1 | 7983.6 | 31.99 (29.76–32.02) |
| f16-batched | 1 | 62.5 | 1997.5 | 30.94 (29.43–32.12) |
| f16-batched | 2 | 132.9 | 3154.1 | 40.12 (34.84–40.98) |
| f16-batched | 4 | 308.8 | 2526.7 | 99.25 (98.24–102.47) |
| q4-batched | 1 | 65.4 | 804.3 | 79.53 (77.91–80.66) |
| q4-batched | 2 | 126.0 | 1364.7 | 93.95 (87.65–94.16) |
| q4-batched | 4 | 283.0 | 1342.6 | 190.58 (190.53–195.54) |

TTFT runs from client request start, including connection setup, to first text; E2E ends at the terminal stream event. Throughput includes client scheduling and fsynced journals, excluding warmup/loading/startup. Small-sample percentiles are descriptive. Collection took 10m17s on battery (74% at start); power/thermals were uncontrolled. RSS snapshots are not peak/GPU memory.

F16 and Q4 each matched 8/8 EOS-allowed toy answers; general quality parity is untested. CPU Kubernetes evidence is separate. NVIDIA/vLLM, AWQ and GPU Kubernetes remain unverified.

`summary.json` and `verification.json` are unchanged. All 368 original artifacts are consolidated: prompts, parsed responses, journals, server observations and logs; no wire-level SSE capture. Only local path prefixes were redacted. `manifest.json` maps original paths/hashes to entries and records the private original ZIP hash.
