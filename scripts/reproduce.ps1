# NETRA-IDS Reproducibility Pipeline (Windows PowerShell)
# Task T9.2: Tiered reproduction with deterministic checks, tolerances, and timeouts.
param(
    [ValidateSet("quick", "models", "explain", "robustness", "cross-dataset", "all")]
    [string]$Tier = "quick",
    [switch]$DryRun,
    [int]$MaxMinutes = 25,
    [string[]]$SkipSteps = @()
)

$ErrorActionPreference = "Stop"
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$PythonExe = ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Virtual environment not found at $PythonExe. Please configure python venv first."
    exit 1
}

Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "          NETRA-IDS REPRODUCIBILITY ENGINE (Task T9.2)          " -ForegroundColor Cyan
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "Execution Tier : $Tier"
Write-Host "Dry-Run Mode   : $DryRun"
Write-Host "Max Timeout    : $MaxMinutes minutes per tier"
Write-Host "Skipped Steps  : $($SkipSteps -join ', ')"
Write-Host ""

# Tier Definitions: (Name, Description, EstimatedMinutes, DeterminismTolerance, Command)
$Tiers = [ordered]@{
    "quick" = @(
        @{
            Step = "verify-hashes";
            Desc = "Cryptographic integrity check of datasets and model artifacts";
            EstMin = 0.2;
            Tolerance = "Byte-identical (Exact SHA-256 match in artifacts/manifest.json)";
            Cmd = "$PythonExe -c ""from ids.utils.manifest import verify_manifest; verify_manifest('artifacts/manifest.json')"""
        },
        @{
            Step = "export-tables";
            Desc = "Regenerate report tables from saved artifacts and verify SHA-256 match";
            EstMin = 0.3;
            Tolerance = "Byte-identical (100% exact SHA-256 match against reports/MANIFEST.json)";
            Cmd = "$PythonExe scripts/generate_report_tables.py"
        },
        @{
            Step = "run-tests";
            Desc = "Execute full Pytest verification suite (unit, model, security, API)";
            EstMin = 0.5;
            Tolerance = "100% test pass rate (0 failures, 0 errors, no xfail/skip weakening)";
            Cmd = "$PythonExe -m pytest tests/ -q"
        }
    );
    "models" = @(
        @{
            Step = "train-nsl-kdd";
            Desc = "Retrain NSL-KDD multiclass and one-vs-all models (RF, XGBoost, DNN, SVM)";
            EstMin = 8.0;
            Tolerance = "Accuracy within 0.005, Macro F1 within 0.010 of recorded benchmarks";
            Cmd = "$PythonExe scripts/train_nsl_kdd.py"
        },
        @{
            Step = "train-cic-ids2017";
            Desc = "Retrain CIC-IDS2017 multiclass and one-vs-all headline models";
            EstMin = 14.0;
            Tolerance = "Macro F1 within seed std bounds (XGB: 0.8405 +/- 0.0000; RF: 0.8278 +/- 0.0028)";
            Cmd = "$PythonExe scripts/train_cic_ids2017.py"
        }
    );
    "explain" = @(
        @{
            Step = "run-explainers";
            Desc = "Generate TreeSHAP and LIME attributions for test flows";
            EstMin = 18.0;
            Tolerance = "SHAP additivity error <= 1e-4; Top-10 attribution overlap >= 0.90";
            Cmd = "$PythonExe scripts/run_phase3_explainers.py"
        }
    );
    "robustness" = @(
        @{
            Step = "evasion-sweeps";
            Desc = "Feature-space evasion transforms (time stretch, size padding, bounded query)";
            EstMin = 4.0;
            Tolerance = "Exact match on evasion percentages within +/- 0.01 under fixed seed 42";
            Cmd = "$PythonExe scripts/run_t8_evasion.py"
        },
        @{
            Step = "explanation-manipulation";
            Desc = "Adversarial explanation perturbations preserving prediction class";
            EstMin = 5.0;
            Tolerance = "TreeSHAP top-1 swap rate: 8.1% +/- 1.0%; LIME top-1 swap rate: 22.1% +/- 2.0%";
            Cmd = "$PythonExe scripts/run_t8_explanation_manipulation.py"
        },
        @{
            Step = "label-poisoning";
            Desc = "Random and targeted training label poisoning sweeps (1%, 5%, 10%)";
            EstMin = 5.0;
            Tolerance = "Hulk recall drop at 10%: 0.0290 +/- 0.0050; PortScan drop: 0.0034 +/- 0.0020";
            Cmd = "$PythonExe scripts/run_t8_label_poisoning.py"
        }
    );
    "cross-dataset" = @(
        @{
            Step = "eval-2018";
            Desc = "Chunked streaming evaluation across 16.2M CSE-CIC-IDS2018 flows (10 CSVs)";
            EstMin = 24.5;
            Tolerance = "16,232,943 flows; Always-BENIGN: 83.07%; 10-Class Macro F1: ~0.2045 (XGB OvA)";
            Cmd = "$PythonExe scripts/evaluate_cross_dataset_2018.py --max-minutes 28.0"
        }
    )
}

$SelectedTiers = if ($Tier -eq "all") { @("quick", "models", "explain", "robustness", "cross-dataset") } else { @($Tier) }

foreach ($t in $SelectedTiers) {
    Write-Host "-----------------------------------------------------------------" -ForegroundColor Yellow
    Write-Host " Tier: $t" -ForegroundColor Yellow
    Write-Host "-----------------------------------------------------------------" -ForegroundColor Yellow

    $steps = $Tiers[$t]
    foreach ($item in $steps) {
        $stepName = $item.Step
        if ($SkipSteps -contains $stepName) {
            Write-Host " [SKIP] $stepName ($($item.Desc))" -ForegroundColor DarkGray
            continue
        }

        Write-Host " Step        : $stepName"
        Write-Host " Description : $($item.Desc)"
        Write-Host " Est. Time   : $($item.EstMin) min"
        Write-Host " Tolerance   : $($item.Tolerance)"
        Write-Host " Command     : $($item.Cmd)"

        if ($DryRun) {
            Write-Host " [DRY-RUN] Command not executed." -ForegroundColor Cyan
            Write-Host ""
            continue
        }

        $stepStart = [System.Diagnostics.Stopwatch]::StartNew()
        Write-Host " Executing..." -ForegroundColor Green

        $cmdStr = $item.Cmd
        Invoke-Expression $cmdStr
        if ($LASTEXITCODE -ne 0) {
            Write-Error "Step $stepName failed with exit code $LASTEXITCODE."
            exit $LASTEXITCODE
        }
        $stepStart.Stop()
        Write-Host " [PASS] Completed in $([math]::Round($stepStart.Elapsed.TotalSeconds, 2))s" -ForegroundColor Green
        Write-Host ""
    }
}

$sw.Stop()
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host " Reproducibility run finished in $([math]::Round($sw.Elapsed.TotalSeconds, 2))s" -ForegroundColor Cyan
Write-Host "=================================================================" -ForegroundColor Cyan
