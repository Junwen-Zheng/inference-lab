# Metal arrival-rate probe

Measured on 13 December 2026 (Sydney): Qwen2.5-1.5B-Instruct, llama.cpp, Apple M4 / 16 GB. All nine model-server sessions offloaded 29/29 layers to Metal and stopped cleanly.

Three profiles × three rates × three repetitions: 27 cases, each with an eight-second arrival window, at most four unfinished requests and four excluded warmups. Outputs were fixed at 64 tokens; EOS ignored, temperature 0, seed 42, prompt cache off. Prompts and tags match across profiles for each rate.

All 252 scheduled arrivals were accounted for: 209 successful completions, 43 client inflight rejections, zero request failures and zero scheduler misses. All 108 warmups succeeded. Client rejections were never sent to the server; they are not successful responses. Collection took 6.56 minutes on battery (79%→74%), with uncontrolled power, thermals and background load.

Counts below total the three repetitions. Timing columns are medians of per-run values, not pooled request percentiles. Output tokens/s includes the final drain.

| Profile | Offered requests/s | Scheduled | Successful | Client drops | Output tokens/s | Arrival E2E p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| f16-batched | 0.5 | 12 | 12 | 0 | 31.99 | 2008 |
| f16-batched | 1 | 24 | 24 | 0 | 52.88 | 3132 |
| f16-batched | 2 | 48 | 35 | 13 | 71.66 | 3233 |
| f16-serial | 0.5 | 12 | 12 | 0 | 31.94 | 2011 |
| f16-serial | 1 | 24 | 21 | 3 | 31.94 | 7146 |
| f16-serial | 2 | 48 | 21 | 27 | 31.78 | 8082 |
| q4-batched | 0.5 | 12 | 12 | 0 | 31.98 | 839 |
| q4-batched | 1 | 24 | 24 | 0 | 63.97 | 839 |
| q4-batched | 2 | 48 | 48 | 0 | 117.80 | 1706 |

Q4 served all 48 scheduled arrivals at 2 requests/s across three short cases. F16 batching served 35/48; serial F16 served 21/48. These observations do not establish sustained capacity or production SLOs. At lower offered rates, token throughput is limited by offered demand.

Arrival-relative latency includes scheduler/worker lateness; request-call latency is separate in `results.csv`. Each response is journaled with flush/fsync before its worker is released, affecting inflight occupancy and full-drain throughput. Small-sample p95 values are descriptive. This is separate from the closed-loop study and CPU Kubernetes evidence; no new answer-quality tests were run. NVIDIA/vLLM, AWQ and GPU Kubernetes remain unverified.

All 311 original artifacts are retained in consolidated JSON, JSONL arrays and byte-counted server-log segments: requests, prompts, journals, model observations, power snapshots and cleanup. This is parsed streaming-client evidence, not a wire-level SSE capture. Only local path prefixes are redacted. `manifest.json` maps every original path/hash to its public entry and hashes the published files; it provides unsigned integrity checks, not independent authenticity. The private original ZIP is unchanged.
