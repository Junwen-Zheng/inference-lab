# CI checks

The [workflow](../.github/workflows/ci.yml) runs on pushes to `main`, pull requests
and manual dispatch. See the [run history](https://github.com/Junwen-Zheng/inference-lab/actions).

| Job | Checks |
| --- | --- |
| Python 3.10 and 3.12 | Shell syntax, compilation/import, unit and HTTP integration tests, committed-report consistency, closed-loop and offered-load synthetic HTTP checks. |
| Kubernetes manifests | Kustomize renders for baseline, batched, AWQ and Prometheus with kubectl 1.35.0. |
| Prometheus rules | Configuration and seven rule scenarios with Promtool 3.15.1. |

Actions use pinned SHAs on Ubuntu 24.04 runners. The kubectl download is
SHA-256 checked. Promtool uses a read-only repository mount and disabled
container networking. Jobs have ten-minute timeouts; a newer run cancels an
older run for the same ref. The workflow has read-only repository permissions
and does not deploy resources or need model weights or cluster credentials.

Run the Python job locally:

```bash
make ci
```

It opens temporary loopback ports and writes `results/smoke.json` and
`results/offered-smoke.json`. Where socket
binding is restricted, run these offline checks instead:

```bash
make unit
make study-check
```

`study-check` regenerates fourteen committed report files in temporary directories
and checks exact bytes against saved evidence. It changes no repository files;
see [report checks](day23-study-check.md) for scope and repair commands. Offline
checks exclude the eight HTTP integration tests and both synthetic HTTP checks.

With kubectl installed, `make k8s-render PROFILE=baseline` (also `batched` and
`awq`) and `make monitoring-render` render manifests without contacting a
cluster. With Promtool 3.15.1 installed, `make monitoring-check` checks its
configuration and rules. Runner downloads and image pulls need network access.

CI verifies code, protocol behaviour, generated reports, manifests and rule
fixtures. It does not establish inference performance, general model quality,
cluster readiness or signed evidence authenticity. Rendering does not validate
Kubernetes API schemas.
