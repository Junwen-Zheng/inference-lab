# Benchmark commands and metrics

Run from the repository root. `make check` runs the Python tests, including
HTTP integration tests that open a loopback port. `make unit` runs offline tests.
`make smoke` starts a temporary synthetic server, checks one streamed request
and stops it. Synthetic timings do not measure model inference.

For a mock benchmark, start `make mock` in another terminal, then run:

```bash
make benchmark
PYTHONPATH=src python3 -m inference_lab.benchmark \
  --config configs/mock.json --concurrency 8 --label mock-c8 \
  --output results/mock-c8.json
make report
```

The default workload has 24 measured requests, two excluded warmups and a
32-unit output ceiling. Seed 42 controls prompt selection. Artifacts retain
the workload hash, settings, environment, summary and request records. Use
fresh output paths. Failed requests stay in the artifact; the CLI exits 1 for
measured failures and 2 for setup or warmup failures.

Workers send their next request after the previous response. This closed-loop
load does not simulate an independent arrival rate. Measured duration includes
worker startup, final drain and any request observer work, including journaling.
Warmups and server startup are excluded.

| Metric | Definition |
| --- | --- |
| Requests/s | Successful requests divided by measured duration. |
| Output tokens/s | Successful output tokens divided by duration; unavailable when usage is missing. |
| Error rate | Failed requests divided by attempted requests. |
| TTFT | Request start to the first nonempty text event. |
| E2E | Request start to receipt of `[DONE]`. |
| TPOT | `(E2E - TTFT) / (output_tokens - 1)`, when at least two tokens are reported. |
| SLO goodput | Successful requests meeting both latency limits, divided by duration. |

Latencies are reported in milliseconds for successful requests. Percentiles
use linear interpolation. Token counts come from server usage, not chunk
counts. TPOT includes stream finalisation overhead; chunk gaps are transport
timings, not true inter-token latency.

The client calls `/v1/completions` on an HTTP(S) origin, optionally ending in
`/v1`. Set `INFERENCE_API_KEY` when authentication is required. Timeouts, malformed
or truncated streams, missing usage and HTTP errors are recorded as failures.

[Reports and sweeps](sweeps.md) describe comparisons and repeated-run summaries.
Keep workloads, sample counts, seeds, output budgets, EOS behaviour and latency
targets aligned. Quantisation comparisons use separate model identities within
an explicit comparison group; this does not imply equivalent answer quality.
