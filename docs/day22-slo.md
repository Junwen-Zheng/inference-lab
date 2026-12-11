# Select an observed operating point

Day 22 checks which measured profile/concurrency combinations meet latency
targets. It reads the verified Day 20 evidence without running inference.
[Saved results](reports/metal-study/slo/README.md) cover two example policies.

From a complete repository checkout, using Python 3.10+:

```bash
make study-slo
make study-slo TTFT_MS=100 E2E_MS=1500 SLO_DIR=results/metal-study-slo-tight
```

The default targets are p95 TTFT ≤ 500 ms and p95 E2E ≤ 5000 ms. A configuration
qualifies only if both bounds and zero errors hold in every one of its three
runs. The selector ranks qualifying configurations by their lowest observed
output tokens/s, then median output tokens/s. Exact ties use profile name,
then lower concurrency. It compares only the nine tested configurations.

Request goodput is separate: successful measured requests meeting both targets
divided by each run's recorded duration. It is recomputed for the chosen targets;
warmups are excluded. A passing p95 does not mean every request passed.

Each fresh output directory contains `analysis.json`, `results.csv` and
`report.html`. They retain all nine configurations, three repetitions, rejection
reasons and the selected point. No match is a valid result with a null winner.
Invalid evidence, nonpositive/nonfinite targets and existing output directories
are refused. HTML works offline.

These are observed short-run results, not a capacity estimate or production SLO
guarantee. Each run has 12 fixed 64-token requests; the host started on battery
at 74%, with uncontrolled power and thermals. The eight toy answers per format
do not establish general quality parity. See the [study limits](day21-report.md).
