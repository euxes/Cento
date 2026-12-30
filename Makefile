# Cento: Classical Chinese Poetry Dual-Transform Couplet Retrieval & Reranking System
# Deterministic one-command lifecycle targets (TECHNICAL.md §8.5)

SHELL := /bin/bash
UV ?= $(shell command -v /opt/homebrew/bin/uv 2>/dev/null || command -v uv)
PNPM ?= $(shell command -v /opt/homebrew/bin/pnpm 2>/dev/null || command -v pnpm)
PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
HOST ?= 127.0.0.1
PORT ?= 8000

.PHONY: help env download build build-s1 test test-e2e bench demo feedback-tune

help:
	@echo "Cento Lifecycle Targets:"
	@echo "  make download      - Fetch open-source corpora, Wikisource classics & academic weights (prints license notices)"
	@echo "  make build         - Run end-to-end offline build pipeline (S1..S8, incremental)"
	@echo "  make test          - Run full unit test & CI behavioral regression gate suite"
	@echo "  make test-e2e      - Run Playwright browser E2E suite against running server"
	@echo "  make bench         - Run 10-concurrency SSE TTFB & p95 latency benchmark"
	@echo "  make feedback-tune - Calibrate weights & export hard negatives from user feedback.sqlite"
	@echo "  make demo          - Warm up ONNX + 4-bucket indexes and start WebUI server on $(HOST):$(PORT)"

env: $(PYTHON)

$(PYTHON): pyproject.toml
	$(UV) venv --python 3.12 --allow-existing
	$(UV) sync

download: env
	$(PYTHON) scripts/download_assets.py

build-s1: env
	$(PYTHON) scripts/build_corpus.py

build: env
	$(PYTHON) scripts/build_all.py

test: env
	$(PYTEST) -q

test-e2e:
	$(PNPM) --dir web test:e2e

bench: env
	$(PYTHON) -m cento.cli bench --url http://$(HOST):$(PORT) --strict

demo: env
	$(PYTHON) -m cento.cli serve --host $(HOST) --port $(PORT)

feedback-tune: env
	$(PYTHON) -m cento.cli feedback-tune --apply
