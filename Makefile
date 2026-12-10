PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
LOGDIR ?= logs
MANIFEST_DIR ?= $(LOGDIR)
CONFIG ?= configs/settings.yaml
TRIM_OUT ?= results/task6
TAG ?= assignment-1
PACKAGE_OUT ?= dist
RUN ?= final_run_$(shell date -u +%Y%m%dT%H%M%S)
LOG ?= $(LOGDIR)/$(RUN).jsonl

.PHONY: setup test lint format demo cases final-run check-log report-numbers experiments probe trim package clean

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install -r requirements-dev.txt

test:
	$(BIN)/python -m pytest -q

lint:
	$(BIN)/ruff check .
	$(BIN)/black --check .

format:
	$(BIN)/ruff check --fix .
	$(BIN)/black .

demo:
	PYTHONPATH=src $(BIN)/python -m servicemate demo

# all 43 cases with the scripted model: no network, no key
cases:
	PYTHONPATH=src $(BIN)/python -m servicemate cases run --config $(CONFIG)

# the final run: all 43 cases with the real model of .env, one new log and its sha256 manifest.
# The Gemini run of the report used: make final-run CONFIG=configs/settings_model_a.yaml
final-run:
	PYTHONPATH=src $(BIN)/python -m servicemate cases run --live --config $(CONFIG) --log $(LOG) --manifest-dir $(MANIFEST_DIR)

# schema, personal details and manifest of a finished log:
# make check-log LOG=logs/t5_model_a.jsonl MANIFEST_DIR=logs/t5_a
check-log:
	PYTHONPATH=src $(BIN)/python -m servicemate log check $(LOG)
	PYTHONPATH=src $(BIN)/python -m servicemate manifest verify $(MANIFEST_DIR)/MANIFEST.sha256

# every number of the report, from the log only: make report-numbers LOG=logs/t5_model_a.jsonl
report-numbers:
	PYTHONPATH=src $(BIN)/python -m servicemate eval report --log $(LOG) --out results

# the experiments of Tasks 2, 3, 5 and 6 with the real model, each one a table (see docs/evaluation.md)
experiments:
	PYTHONPATH=src $(BIN)/python -m servicemate experiment compare --config $(CONFIG) --csv results/compare.csv
	PYTHONPATH=src $(BIN)/python -m servicemate experiment optimise --config $(CONFIG) --csv results/optimise.csv
	PYTHONPATH=src $(BIN)/python -m servicemate experiment verify --config $(CONFIG) --csv results/verify.csv
	PYTHONPATH=src $(BIN)/python -m servicemate experiment prompts --config $(CONFIG) --csv results/prompts.csv
	PYTHONPATH=src $(BIN)/python -m servicemate experiment generation --config $(CONFIG) --csv results/generation.csv
	PYTHONPATH=src $(BIN)/python -m servicemate experiment rungs --config $(CONFIG) --csv results/rungs.csv
	PYTHONPATH=src $(BIN)/python -m servicemate experiment recovery

# the understanding probe: zero-shot and few-shot, prompt v1 and v2, on the dev cases
probe:
	PYTHONPATH=src $(BIN)/python -m servicemate eval probe --config $(CONFIG) --dev --probe-log $(LOGDIR)/probe_$(RUN).jsonl

# Task 6: what the budget manager cut per call and per turn, the stress cases against their gold, a figure per case
trim:
	PYTHONPATH=src $(BIN)/python -m servicemate eval trim --log $(LOG) --out $(TRIM_OUT)

# the submission ZIP: report.pdf and the repository AT THE TAG (not the working tree), after checks.
# make package BITS_ID=2025AA05064 REPORT=path/to/report.pdf   (CHECK=--check-only runs the checks only)
package:
	PYTHONPATH=src $(BIN)/python -m servicemate package --bits-id $(BITS_ID) --report $(REPORT) --tag $(TAG) --out $(PACKAGE_OUT) $(CHECK)

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
