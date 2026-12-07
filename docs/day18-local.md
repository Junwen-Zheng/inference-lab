# Day 18: local Metal verification

Use the existing Apple Silicon Mac. No cloud account or paid service is involved.
This replaces the Colab workflow. The [recorded run](evidence/day18-metal-smoke/README.md)
passed all three profiles on 2026-12-08: 12 measured requests and three warmups,
with zero failures.

## Run

Run from the complete repository: double-click `verify-day18.command`. The
GitHub upload ZIP is a patch to the existing repository, with reviewed evidence;
it does not contain model weights or the runtime cache.
It selects an installed Python 3.10+ and runs preparation, then verification.
Keep the Terminal window open. If macOS blocks the launcher, run these commands
from the repository root instead:

```bash
bash verify-day18.command
```

After cloning or downloading the repository from GitHub, use that Bash command;
website uploads may remove the executable file permission. To rerun verification
without building or downloading, double-click `retry-day18.command`, or use
`make local-verify PYTHON=python3.12`.

Requirements: macOS on Apple Silicon, Python 3.10+, Git, CMake and the Xcode
command-line tools. The intended host is an M4 Mac with 16 GB RAM. Allow 10 GB
free disk space. Missing tools produce an error before setup; the script does
not install global packages.

Preparation builds llama.cpp at the locked commit with Metal enabled, downloads
the official Qwen 2.5 1.5B F16 GGUF and checks its SHA-256. It derives Q4_K_M from
that exact F16 file with the same runtime's quantizer. The initial model download
is about 3.56 GB; valid cached files are reused. Models and build files stay in
`.cache/` and are excluded from Git and evidence ZIPs.

## What passes

Verification starts and stops these profiles sequentially:

| Profile | Weights | Server slots | Context per slot |
| --- | --- | ---: | ---: |
| `f16-serial` | F16 | 1 | 2048 |
| `f16-batched` | Same F16 | 4 | 2048 |
| `q4-batched` | Derived Q4_K_M | 4 | 2048 |

Each profile must show actual Metal layer offload and the expected slot context
in its server log. The server binds only to `127.0.0.1`. The check verifies the
model alias and sends small streamed completions through `/v1/completions`.
Each profile sends one warmup and four measured requests, capped at 16 output
tokens each. Every completion must include nonempty text, integer token usage and the final
`[DONE]` event. Prompt caching is disabled, EOS is allowed, and output is capped. Request tags
are inserted into the user message before the Qwen ChatML template is applied;
the assistant turn starts empty.

Only an overall `PASS` after all three profiles completes Day 18's live gate.
Offline tests alone do not pass it. The run retains request timings, token
counts, errors, model hashes, launch arguments and server logs in `results/`.
Use the final evidence ZIP printed by the command to share the result, including
when the check fails. Never upload `.cache/` or model weights to GitHub.

Downloads have a 30-minute budget and compilation has a 10-minute budget.
Startup is limited to 120 seconds per profile; each request to 30 seconds.
The three-profile verification has a 10-minute budget, excluding preparation
and integrity checks. Setup and startup progress appears every 15 seconds. The
script prints progress and stops its own server when it finishes or fails.
Interrupted runs retain completed request records; an unfinished status is not
a pass. A timed-out download can be retried after checking its log.

## Scope

These tiny samples verify a real local inference path. They cannot establish
tail latency, serving capacity or answer-quality parity. The existing sweep,
HTML comparison and quality commands still target the original mock/vLLM
profiles; a repeated local comparison is a later increment.

Apple Metal and GGUF Q4_K_M are recorded as such. NVIDIA vLLM, AWQ and GPU
Kubernetes remain unverified. Local Kubernetes deployment is also a later step.

The runtime and model pins are in `configs/local-runtime-lock.json`.
[llama.cpp build instructions](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/docs/build.md)
and the [official model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9)
document their upstream requirements and licenses.
