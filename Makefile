# model-online - Makefile
#
# Prerequisites: Python 3.10+ and git.
#
# Common targets:
#   make test     Run the engine and example test suites
#   make gates    Run the delivery gates (engine isolation, no tracked weights/caches)
#   make bundles  Validate the model bundles under bundles/

SHELL := /bin/bash
ROOT := $(CURDIR)

#: Interpreter used by the targets; override for a venv elsewhere
#: (`make test PY=.venv/bin/python`).
PY ?= python3

.DEFAULT_GOAL := help

.PHONY: help test gates bundles

help: ## Show available commands
	@echo 'model-online'
	@echo
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-10s %s\n", $$1, $$2}'

test: ## Run the engine and example test suites
	PYTHONDONTWRITEBYTECODE=1 $(PY) -m pytest -q -p no:cacheprovider
	PYTHONDONTWRITEBYTECODE=1 $(PY) -m pytest -q -p no:cacheprovider examples/model-service-template/tests

gates: ## Run the delivery gates
	bash scripts/check_delivery_gates.sh

bundles: ## Validate the model bundles under bundles/
	PYTHONDONTWRITEBYTECODE=1 $(PY) bundles/scripts/validate_bundles.py
