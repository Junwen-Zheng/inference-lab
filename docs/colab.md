# Colab attempt (superseded)

Use [Day 18 local verification](day18-local.md) for the current workflow. This
notebook is retained for diagnosis; the disconnected attempt produced no
recoverable measurements.

Open [the notebook](https://colab.research.google.com/github/Junwen-Zheng/inference-lab/blob/main/notebooks/day18_colab.ipynb),
or use Colab's **File → Upload notebook** with the standalone file. Select
**Runtime → Change runtime type → GPU**, save, then choose **Runtime → Run all**.
Keep the tab open and allow multiple downloads for checkpoints. No paid plan,
SSH, public tunnel or Drive mount is needed. If Colab cannot assign a GPU,
cancel the CPU fallback and stop; [free GPU availability varies](https://research.google.com/colaboratory/faq.html).

The first code cell defaults to `RUN_MODE = "PILOT"`. It checks the serving and
collection path before attempting the longer experiment. Both modes use all
three profiles, concurrency 1/4/8 and three repetitions: 27 cases total.

| Mode | Measured requests/case | Output ceiling | Warmups/case | Request deadline |
| --- | ---: | ---: | ---: | ---: |
| PILOT | 12 | 64 tokens | 2 | 30 seconds |
| FULL | 120 | 192 tokens | 8 | 120 seconds |

Pilot collects 324 measured requests, 54 warmups and 24 separate quality requests.
Its sample count cannot support reliable tail-latency or capacity claims.
Review the pilot before changing `RUN_MODE` to `"FULL"`; that mode preserves
the original 3,240-request campaign. Modes have distinct comparison groups,
effective configuration files and recorded environment metadata. Do not mix them.

Pilot has a 180-second case budget, a 15-minute collection budget from the first
ready model, and a 30-minute overall campaign budget. Collection includes later
profile startup and reports; overall time excludes package installation.
Full mode allows one hour per sweep and three hours overall. These are guards,
not completion estimates; polling, cleanup and export can add time.

Setup requires Linux x86_64, Python 3.11–3.14, compute capability >=7.5,
driver >=575.57.08 and 25 GiB free disk. It checks source commit
`cf9905540aa252f35149976c1aed171458e50b1a` and the fixed workload hash.
An isolated environment uses the published-hash
[vLLM 0.32.0 CUDA 12.9 wheel](https://github.com/vllm-project/vllm/releases/expanded_assets/v0.32.0)
and PyTorch 2.13.0+cu129 without replacing notebook kernel packages.
The checkpoints, tokenizer revisions, seed 42, EOS behaviour and 2,048-token
context remain fixed. Every profile uses eager execution and `TRITON_ATTN`.
This loopback notebook process differs from the Docker/Kubernetes execution path;
actual GPU Kubernetes validation remains pending.

Progress shows completed requests, failures, TTFT, E2E latency and output tokens.
A saved client observer journals completed requests, including warmups, and its
hash is retained. Observer work is included in client elapsed time. Checkpoint
compression happens between timed cases; the child waits for acknowledgement.
An interrupted case journal is partial evidence, not a completed benchmark.

A partial ZIP is saved after every completed case and profile. Browser downloads
are attempted after the first case and each profile, then for the final ZIP.
A returned download callback does not confirm browser receipt. Keep downloaded
copies: files left only on Colab can disappear with the runtime. Checkpoints
retain original running/partial statuses and exact file hashes; they are not
final reports and are not resumed automatically across GPU sessions.

The final ZIP contains raw runs, journals, server/setup logs, runtime metadata,
quality answers, repetition summaries, HTML/CSV reports and hashes. Read
`session.json`; completed collection may still include failed requests or answer
mismatches. Reports compare individual runs, not pooled latency percentiles;
the eight-case answer suite cannot establish general quality parity.
If collection stops, run the last download cell once if necessary and share
the ZIP. Setup failures export diagnostics only.

An initial T4 attempt completed setup but recorded 41 minutes of baseline sweep
heartbeats before disconnection. No completed measurement artifacts were recovered
from the saved notebook. The output does not establish the disconnect cause or
whether inference was progressing. The revised runner has been tested offline;
its GPU execution still needs verification.
