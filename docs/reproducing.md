# Reproduce the saved reports

Use Python 3.10+ and Make. The saved-data checks use only the Python standard
library; model weights and serving runtimes are separate.

From a fresh checkout:

```bash
git clone https://github.com/Junwen-Zheng/inference-lab.git
cd inference-lab
PYTHONDONTWRITEBYTECODE=1 make unit
PYTHONDONTWRITEBYTECODE=1 make study-check
```

Cloning needs network access. The two Make commands run offline. The report
check should print `PASS: 14 committed report files match verified evidence`.
It validates both evidence exports, recomputes the metrics and compares the
generated files with the committed bytes. Temporary outputs are removed and
the checkout is left unchanged. CI runs the same check on Python 3.10 and 3.12.

| Saved data | Generated files checked |
| --- | --- |
| [Closed-loop Metal study](evidence/day20-metal-study/README.md) | HTML, SVG, CSV and validation JSON under `docs/reports/metal-study`; analysis JSON, HTML and CSV for each of the two `slo` policies. |
| [Metal arrival-rate probe](evidence/day25-metal-offered/README.md) | HTML, SVG, CSV and validation JSON under `docs/reports/metal-offered`. |

On failure, the command returns a nonzero status and identifies the affected
path. Use the [regeneration commands](day23-study-check.md) to create fresh
outputs, review the differences and update the corresponding files together.
The check never repairs committed files automatically.

This reproduces calculations from saved measurements. A new hardware run can
produce different timings; [study](day20-study.md) and
[arrival-probe](day25-metal-offered.md) commands are separate. Handwritten README
tables and prose are outside the gate, and unsigned hashes do not independently
authenticate the measurements. Battery use, short probes and the recorded
hardware limits still apply. NVIDIA/vLLM, AWQ and GPU Kubernetes remain unverified.
