# NETRA-IDS Master Makefile (Phase 9: Task T9.2)
.PHONY: help reproduce quick models explain robustness cross-dataset verify test lint clean

PYTHON := .venv/bin/python
ifeq ($(OS),Windows_NT)
    PYTHON := .venv/Scripts/python.exe
endif

help:
	@echo "NETRA-IDS Reproduction and Verification Targets:"
	@echo "  make quick          - Quick verification: hashes, table export, tests (~45s)"
	@echo "  make reproduce      - Alias for 'make quick'"
	@echo "  make models         - Retrain headline models across NSL-KDD and CIC-IDS2017 (~22m)"
	@echo "  make explain        - Regenerate SHAP and LIME explanation attributions (~18m)"
	@echo "  make robustness     - Run Phase 8 evasion, explanation attack, poisoning sweeps (~15m)"
	@echo "  make cross-dataset  - Run CSE-CIC-IDS2018 cross-dataset evaluation (~25m)"
	@echo "  make verify         - Execute full verify.ps1 / verify.sh 7-point audit"
	@echo "  make test           - Run Pytest test suite"
	@echo "  make clean          - Remove temporary caches and pyc files"

reproduce: quick

quick:
	$(PYTHON) -c "from ids.utils.manifest import verify_manifest; verify_manifest('artifacts/manifest.json')"
	$(PYTHON) scripts/generate_report_tables.py
	$(PYTHON) -m pytest tests/ -q

models:
	$(PYTHON) scripts/train_nsl_kdd.py
	$(PYTHON) scripts/train_cic_ids2017.py

explain:
	$(PYTHON) scripts/run_phase3_explainers.py

robustness:
	$(PYTHON) scripts/run_t8_evasion.py
	$(PYTHON) scripts/run_t8_explanation_manipulation.py
	$(PYTHON) scripts/run_t8_label_poisoning.py

cross-dataset:
	$(PYTHON) scripts/evaluate_cross_dataset_2018.py --max-minutes 28.0

verify:
ifeq ($(OS),Windows_NT)
	powershell -ExecutionPolicy Bypass -File scripts/verify.ps1
else
	bash scripts/verify.sh
endif

test:
	$(PYTHON) -m pytest tests/ -v

lint:
	$(PYTHON) -m ruff check src/ tests/ scripts/
	$(PYTHON) -m ruff format --check src/ tests/ scripts/

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
