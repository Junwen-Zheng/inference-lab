# Check committed reports

From a complete repository checkout:

```bash
make study-check
```

The command validates the saved Day 20 and Day 25 evidence, regenerates reports
in temporary directories and compares fourteen committed files byte for byte:

- Four study outputs under `docs/reports/metal-study`.
- Three SLO outputs for 500/5000 ms targets under `slo/default`.
- Three SLO outputs for 100/1500 ms targets under `slo/tight`.
- Four arrival-rate outputs under `docs/reports/metal-offered`.

It returns a nonzero status for missing, changed or symlinked report files and
prints the affected relative path. Temporary files are removed; repository files
are left untouched. No model weights, server, GPU, downloads or network connection
are needed. `make ci` runs the same check on Python 3.10 and 3.12.

If a report is stale, regenerate into a fresh directory with
[`make study-report`](day21-report.md), [`make study-slo`](day22-slo.md) or
[`make offered-report`](day26-offered-report.md).
Review the differences, then update the corresponding committed outputs together.
The check does not update expected files automatically.

This verifies generated report consistency. Manual README prose and tables are
outside its scope, and the unsigned evidence manifest is not independent proof
of authenticity. The original study limitations still apply.
