PYTHON ?= python3
PROMTOOL ?= promtool
PROFILE ?= baseline
SWEEP_DIR ?= results/mock-sweep
SUMMARY_DIR ?= $(SWEEP_DIR)-summary
REPORT_DIR ?= results/metal-study-report
SLO_DIR ?= results/metal-study-slo
TTFT_MS ?= 500
E2E_MS ?= 5000
OFFERED_CONFIG ?= configs/offered-load.json
OFFERED_OUTPUT ?= results/offered-load.json
OFFERED_REPORT_DIR ?= results/offered-study-report
QUALITY_DIR ?= results/quality-$(PROFILE)
QUALITY_ENVIRONMENT ?= results/environment.json
QUALITY_REFERENCE ?= results/quality-batched/quality.json
QUALITY_CANDIDATE ?= results/quality-awq/quality.json
QUALITY_REPORT_DIR ?= results/quality-comparison
export PYTHONPATH := $(CURDIR)/src:$(PYTHONPATH)

.PHONY: ci check test smoke mock benchmark sweep sweep-summary report gpu-plan k8s-render monitoring-render monitoring-check quality quality-report unit local-prepare local-verify local-k8s-plan local-k8s-verify local-study-plan local-study study-report study-slo study-check offered-plan offered-load offered-smoke local-offered-plan local-offered-study offered-report
check:
	$(PYTHON) -m compileall -q src tests scripts
	$(PYTHON) -c "import inference_lab; print('Package import passed')"
	$(MAKE) test PYTHON="$(PYTHON)"

test:
	$(PYTHON) -m unittest discover -s tests -v

ci:
	sh -n deploy/local-k8s/install-packages.sh
	bash -n verify-day25.command
	bash -n verify-day21.command
	bash -n verify-day20.command
	bash -n verify-day19.command
	bash -n verify-day18.command
	bash -n retry-day18.command
	bash -n deploy/docker/run.sh
	bash -n scripts/deploy.sh
	$(MAKE) check PYTHON="$(PYTHON)"
	$(MAKE) study-check PYTHON="$(PYTHON)"
	$(MAKE) smoke PYTHON="$(PYTHON)"
	$(MAKE) offered-smoke PYTHON="$(PYTHON)"

smoke:
	$(PYTHON) scripts/smoke.py

mock:
	$(PYTHON) -m inference_lab.mock_server

benchmark:
	$(PYTHON) -m inference_lab.benchmark --config configs/mock.json --output results/mock-benchmark.json

sweep:
	$(PYTHON) -m inference_lab.sweep --config configs/mock.json --profile mock --concurrency 1 4 8 --repetitions 3 --cooldown-s 0 --output-dir "$(SWEEP_DIR)"

sweep-summary:
	$(PYTHON) -m inference_lab.aggregate "$(SWEEP_DIR)/sweep.json" --output-dir "$(SUMMARY_DIR)"

report:
	$(PYTHON) -m inference_lab.report results/mock-benchmark.json --output results/report.html --csv results/summary.csv

gpu-plan:
	bash deploy/docker/run.sh "$(PROFILE)" --dry-run

k8s-render:
	@bash scripts/deploy.sh render "$(PROFILE)"

monitoring-render:
	@kubectl kustomize deploy/observability

monitoring-check:
	"$(PROMTOOL)" check config deploy/observability/prometheus.yml
	"$(PROMTOOL)" test rules tests/test_prometheus_rules.yml

quality:
	$(PYTHON) -m inference_lab.quality --config configs/quality.json --profile "$(PROFILE)" --environment "$(QUALITY_ENVIRONMENT)" --output-dir "$(QUALITY_DIR)"

quality-report:
	$(PYTHON) -m inference_lab.quality_report "$(QUALITY_REFERENCE)" "$(QUALITY_CANDIDATE)" --output-dir "$(QUALITY_REPORT_DIR)"

unit:
	sh -n deploy/local-k8s/install-packages.sh
	bash -n verify-day25.command
	bash -n verify-day21.command
	bash -n verify-day20.command
	bash -n verify-day19.command
	bash -n verify-day18.command
	bash -n retry-day18.command
	bash -n deploy/docker/run.sh
	bash -n scripts/deploy.sh
	$(PYTHON) -m unittest discover -s tests -p 'test_metrics.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_client.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_benchmark.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_report.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_launch.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_deploy.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_sweep.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_aggregate.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_quality.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_quality_report.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_gpu_workload.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_gpu_evidence.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_lambda_deadline.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_colab_notebook.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_local_inference.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_local_launcher.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_k8s_client.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_local_kubernetes.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_apt_install.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_local_study.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_study_report.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_study_slo.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_study_check.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_offered_load.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_local_offered_study.py' -v
	$(PYTHON) -m unittest discover -s tests -p 'test_offered_report.py' -v

local-prepare:
	$(PYTHON) scripts/local-inference.py prepare

local-verify:
	$(PYTHON) scripts/local-inference.py verify

local-k8s-plan:
	$(PYTHON) scripts/local-kubernetes.py plan

local-k8s-verify:
	$(PYTHON) scripts/local-kubernetes.py run

local-study-plan:
	$(PYTHON) scripts/local-study.py plan

local-study:
	$(PYTHON) scripts/local-study.py run

study-report:
	$(PYTHON) -m inference_lab.study_report docs/evidence/day20-metal-study --output-dir "$(REPORT_DIR)"

study-slo:
	$(PYTHON) -m inference_lab.study_slo docs/evidence/day20-metal-study --ttft-ms "$(TTFT_MS)" --e2e-ms "$(E2E_MS)" --output-dir "$(SLO_DIR)"

study-check:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m inference_lab.study_check --root "$(CURDIR)"

offered-plan:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m inference_lab.offered_load --config "$(OFFERED_CONFIG)" --plan

offered-load:
	$(PYTHON) -m inference_lab.offered_load --config "$(OFFERED_CONFIG)" --output "$(OFFERED_OUTPUT)"

offered-smoke:
	$(PYTHON) scripts/offered-smoke.py

local-offered-plan:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) scripts/local-offered-study.py plan

local-offered-study:
	$(PYTHON) scripts/local-offered-study.py run

offered-report:
	$(PYTHON) -m inference_lab.offered_report docs/evidence/day25-metal-offered --output-dir "$(OFFERED_REPORT_DIR)"
