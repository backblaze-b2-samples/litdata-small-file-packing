.PHONY: setup install test lint verify

setup:
	uv sync --locked --all-extras

install:
	uv tool install --editable .

test:
	uv run --locked --no-sync pytest -q -p no:cacheprovider -m 'not live'

lint:
	uv run --locked --no-sync ruff check src tests examples

verify: lint test
	uv lock --check
