# Arrival-rate report

The [saved report](reports/metal-offered/README.md) verifies and charts the
Day 25 Metal probe without contacting a server or loading model weights.
It uses the published [evidence](evidence/day25-metal-offered/README.md).

From a complete checkout:

```bash
make offered-report
```

Open `results/offered-study-report/report.html`. The directory also contains
`charts.svg`, `results.csv` and `validation.json`. Existing output directories
are refused; use a fresh path for another generation:

```bash
make offered-report OFFERED_REPORT_DIR=results/offered-study-report-2
```

The verifier checks published hashes and original artifact coverage, then
recomputes request metrics and arrival accounting. It checks prompts, journals,
runtime identities, server observations, cleanup and power snapshots before
creating output. These are unsigned integrity and consistency checks, not
independent authentication of the experiment.

Charts show successful arrivals versus client drops, successful-response
arrival latency and output token throughput. Each cell retains three separate
runs; plotted medians and observed ranges do not pool request percentiles or
represent confidence intervals. The report includes all per-run values.

Offered/admitted rates use the planned eight-second window. Token throughput
uses the full duration including drain. Latency is conditional on successful
responses, so it must be read alongside rejection counts. Client rejections
were never sent as HTTP requests; zero request failures does not mean every
scheduled arrival was served.

The host ran on battery, with uncontrolled thermals and background load. These
short probes do not establish sustained capacity, production SLOs or general
answer quality. The report keeps this evidence separate from the closed-loop
study, CPU Kubernetes serving and unverified NVIDIA/AWQ/GPU Kubernetes execution.
