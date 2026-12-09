# Day 19: local Kubernetes serving

Run Qwen2.5-1.5B Q4_K_M on CPU in a local Colima/k3s cluster. A client Job sends two streamed requests through a ClusterIP Service. This checks deployment and routing, not batching performance or model quality. It is separate from Day 18's native Metal run. The [recorded run](evidence/day19-kubernetes-cpu/README.md) passed on 2026-12-10: two successful streamed completions, namespace deletion and VM shutdown. No rerun is needed for GitHub submission.

Extract the Day 19 ZIP beside the existing `DAY-18-LOCAL 4` folder. Keep that folder and its hidden `.cache` directory. Double-click `verify-day19.command`.

The launcher needs Apple Silicon, macOS 13+, Python 3.10+, Homebrew and at least 12 GiB free disk. It installs missing `colima`, `docker`, `kubernetes-cli` and `docker-buildx` Homebrew formulae. These tools are free; Docker Desktop, cloud accounts and subscriptions are unnecessary. First setup downloads the VM, base image and build packages. It never downloads model weights. If the existing weights are on a different filesystem, it copies the 1.12 GB Q4 file into the local mount cache once.

The script verifies the cached source/model SHA-256 values against Day 18's successful run, builds an ARM64 CPU-only image, hardlinks the Q4 file into a mount directory without spaces, starts a 4-CPU/6-GiB VM with that read-only mount and waits for a Ready server. Both completions must contain text, integer token usage and `[DONE]`. Startup logs must show CPU model storage without GPU offload. The running container's image is checked against the built image.

Stages print progress every 15 seconds. The run has a 30-minute overall budget, followed by bounded diagnostic collection and cleanup. Individual setup/build/startup/request stages have shorter limits. First setup can take several minutes. The script deletes its temporary namespace and stops its own VM before reporting `PASS`; a VM-stop failure makes verification fail. Images and the VM disk remain cached for retries.

Keep the printed `results/day19-kubernetes-*.zip`. `verification.json` must say `"status": "pass"`, `"vm_stopped": true` and `"successful_requests": 2` inside `observation`. The archive contains manifests, node/Pod/image identity, Service endpoints, requests, model/source hashes, logs and cleanup output. On failure, send the diagnostic ZIP for review. These archives contain local paths and cluster details; review them before publication.

From an existing repository checkout:

```bash
make local-k8s-plan
make local-k8s-verify PYTHON=python3.12
```

The Make verification target requires the tools to be installed already. To select a cache explicitly:

```bash
python3.12 scripts/local-kubernetes.py run --install-tools \
  --day18-cache "/path/to/DAY-18-LOCAL 4/.cache/local-inference"
```

Only the task's `inference-lab-day19` profile is managed. Colima/Docker/Kubernetes configuration and build files use `~/.cache/inference-lab/day19`. Lima VM files use `~/.il19` to keep SSH socket paths below macOS's 104-byte limit; the full socket name is checked before setup. Colima also keeps a kubeconfig backup under `~/.kube/.colima-inference-lab-day19`. Existing default contexts and SSH configuration are not changed. Do not run two Day 19 launches together.

The runtime source and model are pinned. The Ubuntu base tag resolves to a digest at build time; that digest, the resulting image ID and installed tool versions are captured. Package repositories can change between builds. Container package setup fetches indexes by hash, requires complete index updates and retries the full update/install sequence at most three times with fresh indexes. Package signature and checksum checks remain enabled; a persistent mirror failure stops the build. The saved CPU Kubernetes run has been reviewed against the original archive and executed source hashes. NVIDIA/CUDA, AWQ, GPU Kubernetes and repeated performance/quality comparisons remain pending.

References: [Colima setup](https://colima.run/docs/commands/), [Colima mount/config handling](https://github.com/abiosoft/colima/blob/main/cmd/start.go), [Docker CLI configuration](https://docs.docker.com/reference/cli/docker/), [pinned llama.cpp source](https://github.com/ggml-org/llama.cpp/tree/1579b02545274244eb159d204218d8dfab37baf0).
