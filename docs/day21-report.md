# Reproduce the study report

Day 21 reads the saved Day 20 evidence. It does not start a server or use model
weights. The [committed report](reports/metal-study/README.md) contains the
same results as the generated HTML, CSV and validation record.

Double-click `verify-day21.command`, or run from the repository root:

```bash
make study-report
```

Use a fresh destination for another copy:

```bash
make study-report REPORT_DIR=results/metal-study-report-2
```

Open `report.html` locally. It needs no network connection or JavaScript.
`results.csv` retains the individual repetition values and observed ranges.
`charts.svg` is the chart used on GitHub. `validation.json` records the evidence
checks. Existing destinations are refused;
invalid evidence produces an error before a report is written.

The verifier checks published-file hashes, the full case grid, prompt mappings,
recorded controls, journals, summaries and paired answers. It recomputes request
metrics using each run's recorded elapsed duration, then aggregates the three
run values. A median of run-level p95 values is not a pooled percentile; the
minimum and maximum are observed runs, not confidence intervals.

Hashes detect inconsistencies against the accompanying manifest. They are not
signatures or independent authentication of the original private archive. The
original archive and per-source hashes remain provenance from the reviewed
export. No input files are modified.

This session started on battery power at 74%, with uncontrolled power and
thermals. Throughput includes client scheduling and journal writes. Short,
fixed-output, closed-loop requests and eight toy answer checks per format limit
what these results establish. CPU Kubernetes, NVIDIA/vLLM and AWQ are separate.
