.PHONY: check-submission run eval api test bench dashboard lint docker-build docker-run sync sample validate-config

UV := uv run --frozen

sync:
	uv sync --frozen

run: sync
	@start=$$(date +%s); \
	$(UV) python -m voiceguard run; \
	echo "make run total: $$(( $$(date +%s) - start ))s"

sample: sync
	$(UV) python scripts/generate_sample.py

validate-config: sync
	$(UV) python -m voiceguard validate-config

test: sync
	$(UV) pytest --cov --cov-report=term-missing --cov-report=json:reports/coverage.json --junitxml=reports/junit.xml
	$(UV) python scripts/test_summary.py

lint: sync
	$(UV) ruff check src tests
	$(UV) ruff format --check src tests
	$(UV) mypy

# Throughput, latency percentiles, held-out quality + CIs, calibration, ablation -> reports/.
bench: sync
	$(UV) python -m voiceguard bench

# Held-out evaluation + ablation (writes reports/semantic_eval.{md,json}); not part of `make run`.
eval: sync
	$(UV) python -m voiceguard eval

# HTTP API on :8000 (trains the semantic model at start-up; VOICEGUARD_MODEL=0 to skip).
api: sync
	$(UV) uvicorn voiceguard.api.main:app --host 0.0.0.0 --port 8000

# Dashboard on :8501. Separate from `make run`: it only reads out/ and reports/.
dashboard: sync
	$(UV) streamlit run src/voiceguard/dashboard/app.py --server.port 8501 --server.headless true

docker-build:
	docker build -t voiceguard .

docker-run:
	docker run --rm voiceguard

# SUBMISSION.md gate: <= 800 words, template headings, every number traceable to reports/.
check-submission: sync
	$(UV) python scripts/check_submission.py
