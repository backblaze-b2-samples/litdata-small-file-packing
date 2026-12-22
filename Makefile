.PHONY: setup install test lint verify

setup:
	uv sync --locked --all-extras

install:
	uv tool install --editable .

test:
	uv run --offline --locked --no-sync pytest -q -p no:cacheprovider -m 'not live'

lint:
	uv run --offline --locked --no-sync ruff check

verify: lint test
	uv lock --check --offline
	bash scripts/tests/test-gpu-prefix.sh
	bash -n infra/gpu-vm/setup.sh
	bash -n examples/bridgedata/fetch.sh
