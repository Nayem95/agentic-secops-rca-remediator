.PHONY: help setup data validate-data train-ml baseline public-baseline test lint benchmark benchmark-offline sweep plot report note clean

PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
Trials ?= 3
SEED ?= 42

help:
	@echo "Agentic SecOps RCA & Auto-Remediation Benchmark"
	@echo ""
	@echo "Targets:"
	@echo "  make setup             Create venv and install Python dependencies"
	@echo "  make data              Generate clean-room synthetic Wazuh telemetry splits"
	@echo "  make validate-data     Verify schema, class balance, and zero template leakage"
	@echo "  make train-ml          Train Tier-1 ML models (XGBoost, RF, LogReg, IsolationForest)"
	@echo "  make baseline          Run offline baselines (Static Regex + Pure ML) on std & drift"
	@echo "  make public-baseline   Run offline baseline on converted LogHub/CIC-IDS2017 slice"
	@echo "  make benchmark         Run full 4-way 3-trial benchmark (requires GOOGLE_API_KEY)"
	@echo "  make benchmark-offline Run smoke benchmark using regex+ML+mock (dry-run only; tagged mock)"
	@echo "  make sweep             Run Tier-1 confidence threshold Pareto sweep"
	@echo "  make plot              Generate 300 DPI publication-grade figures"
	@echo "  make report            Update README.md results block strictly from real CSV/JSON outputs"
	@echo "  make test              Run pytest suite (works offline, no API key needed)"
	@echo "  make lint              Run ruff lint checks"
	@echo "  make note              Compile docs/technical_note.tex to PDF (requires pdflatex)"
	@echo "  make clean             Remove generated caches and model artifacts"

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt
	@echo "Setup complete. Copy .env.example to .env and add GOOGLE_API_KEY for live ADK runs."

data:
	$(PYTHON) data/generate_logs.py --seed $(SEED)

validate-data:
	$(PYTHON) data/generate_logs.py --validate-only

train-ml:
	$(PYTHON) -m agents.baseline_ml --train

baseline:
	$(PYTHON) evaluation/run_benchmark.py --mode offline --trials $(Trials) --seed $(SEED)

public-baseline:
	$(PYTHON) evaluation/run_benchmark.py --mode offline --dataset loghub --trials $(Trials) --seed $(SEED)

benchmark:
	$(PYTHON) evaluation/run_benchmark.py --mode live --trials $(Trials) --seed $(SEED)

benchmark-offline:
	$(PYTHON) evaluation/run_benchmark.py --mode mock --trials $(Trials) --seed $(SEED) --output evaluation/results/mock_smoke_summary.csv

sweep:
	$(PYTHON) evaluation/threshold_sweep.py --input evaluation/results/per_event_predictions.jsonl

plot:
	$(PYTHON) evaluation/plot_results.py

report:
	$(PYTHON) evaluation/render_report.py

test:
	pytest -v

lint:
	ruff check agents data evaluation tests

note:
	cd docs && pdflatex -interaction=nonstopmode technical_note.tex && pdflatex -interaction=nonstopmode technical_note.tex

clean:
	rm -rf .pytest_cache .ruff_cache artifacts models __pycache__
	find . -name "__pycache__" -type d -exec rm -rf {} +
