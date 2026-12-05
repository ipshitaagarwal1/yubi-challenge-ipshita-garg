.PHONY: run test bench dashboard lint docker-build docker-run sync sample validate-config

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
	$(UV) pytest --cov --cov-report=term-missing

lint: sync
	$(UV) ruff check src tests
	$(UV) ruff format --check src tests
	$(UV) mypy

bench: sync
	@echo "bench: not implemented yet (Phase 9)"; exit 1

dashboard: sync
	@echo "dashboard: not implemented yet (Phase 8)"; exit 1

docker-build:
	docker build -t voiceguard .

docker-run:
	docker run --rm voiceguard
