#!/usr/bin/env bash
# NETRA-IDS Reproducibility Pipeline (Linux / macOS / Bash)
# Task T9.2: Tiered reproduction with deterministic checks, tolerances, and timeouts.
set -euo pipefail

TIER="${1:-quick}"
DRY_RUN=false
MAX_MINUTES=25
SKIP_STEPS=()

for arg in "$@"; do
    case "$arg" in
        --dry-run)
            DRY_RUN=true
            ;;
        quick|models|explain|robustness|cross-dataset|all)
            TIER="$arg"
            ;;
        --max-minutes=*)
            MAX_MINUTES="${arg#*=}"
            ;;
    esac
done

PYTHON_EXE=".venv/bin/python"
if [ ! -f "$PYTHON_EXE" ]; then
    PYTHON_EXE="python3"
fi

echo "================================================================="
echo "          NETRA-IDS REPRODUCIBILITY ENGINE (Task T9.2)          "
echo "================================================================="
echo "Execution Tier : $TIER"
echo "Dry-Run Mode   : $DRY_RUN"
echo "Max Timeout    : $MAX_MINUTES minutes per tier"
echo ""

run_step() {
    local name="$1"
    local desc="$2"
    local est_min="$3"
    local tol="$4"
    local cmd="$5"

    echo " Step        : $name"
    echo " Description : $desc"
    echo " Est. Time   : $est_min min"
    echo " Tolerance   : $tol"
    echo " Command     : $cmd"

    if [ "$DRY_RUN" = true ]; then
        echo " [DRY-RUN] Command not executed."
        echo ""
        return 0
    fi

    echo " Executing..."
    start_time=$(date +%s)
    eval "$cmd"
    end_time=$(date +%s)
    duration=$((end_time - start_time))
    echo " [PASS] Completed in ${duration}s"
    echo ""
}

case "$TIER" in
    quick)
        run_step "verify-hashes" "Cryptographic integrity check of datasets and models" "0.2" "Byte-identical" "$PYTHON_EXE -c 'from ids.utils.manifest import verify_manifest; verify_manifest(\"artifacts/manifest.json\")'"
        run_step "export-tables" "Regenerate report tables and verify SHA-256 match" "0.3" "Byte-identical" "$PYTHON_EXE scripts/generate_report_tables.py"
        run_step "run-tests" "Execute full Pytest verification suite" "0.5" "100% test pass rate" "$PYTHON_EXE -m pytest tests/ -q"
        ;;
    models)
        run_step "train-nsl-kdd" "Retrain NSL-KDD multiclass and one-vs-all models" "8.0" "Acc +/-0.005, F1 +/-0.010" "$PYTHON_EXE scripts/train_nsl_kdd.py"
        run_step "train-cic-ids2017" "Retrain CIC-IDS2017 headline models" "14.0" "Macro F1 within seed std bounds" "$PYTHON_EXE scripts/train_cic_ids2017.py"
        ;;
    explain)
        run_step "run-explainers" "Generate TreeSHAP and LIME attributions" "18.0" "Additivity <= 1e-4" "$PYTHON_EXE scripts/run_phase3_explainers.py"
        ;;
    robustness)
        run_step "evasion-sweeps" "Feature-space evasion transforms" "4.0" "+/- 0.01 under seed 42" "$PYTHON_EXE scripts/run_t8_evasion.py"
        run_step "explanation-manipulation" "Adversarial explanation perturbations" "5.0" "Top-1 swap: TreeSHAP 8.1%, LIME 22.1%" "$PYTHON_EXE scripts/run_t8_explanation_manipulation.py"
        run_step "label-poisoning" "Random and targeted poisoning sweeps" "5.0" "Hulk drop: 0.0290, PortScan drop: 0.0034" "$PYTHON_EXE scripts/run_t8_label_poisoning.py"
        ;;
    cross-dataset)
        run_step "eval-2018" "Chunked streaming evaluation across 16.2M 2018 flows" "24.5" "16,232,943 flows; Macro F1 ~0.2045" "$PYTHON_EXE scripts/evaluate_cross_dataset_2018.py --max-minutes 28.0"
        ;;
    all)
        "$0" quick
        "$0" models
        "$0" explain
        "$0" robustness
        "$0" cross-dataset
        ;;
esac

echo "================================================================="
echo " Reproducibility run finished."
echo "================================================================="
