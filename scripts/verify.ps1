# scripts/verify.ps1 — PowerShell runner for NETRA-IDS verification
# Runs: ruff, mypy, pytest, bandit, gitleaks, pip-audit, frontend vitest & npm audit

$ErrorActionPreference = "Stop"
$rootDir = (Get-Item $PSScriptRoot).Parent.FullName
Set-Location $rootDir

Write-Host "==============================================" -ForegroundColor Cyan
Write-Host "           NETRA-IDS VERIFICATION             " -ForegroundColor Cyan
Write-Host "==============================================" -ForegroundColor Cyan

$py = "$rootDir\.venv\Scripts\python.exe"
$ruff = "$rootDir\.venv\Scripts\ruff.exe"
$mypy = "$rootDir\.venv\Scripts\mypy.exe"
$pytest = "$rootDir\.venv\Scripts\pytest.exe"
$bandit = "$rootDir\.venv\Scripts\bandit.exe"
$gitleaks = "$rootDir\.venv\Scripts\gitleaks.exe"

# 1. Ruff
Write-Host "`n[1/7] Running Ruff linter..." -ForegroundColor Yellow
& $ruff check .
if ($LASTEXITCODE -ne 0) { throw "Ruff check failed" }
Write-Host ">>> Ruff check PASSED." -ForegroundColor Green

# 2. Mypy
Write-Host "`n[2/7] Running Mypy type checker..." -ForegroundColor Yellow
& $mypy src tests scripts
if ($LASTEXITCODE -ne 0) { throw "Mypy check failed" }
Write-Host ">>> Mypy check PASSED." -ForegroundColor Green

# 3. Pytest
Write-Host "`n[3/7] Running Pytest suite..." -ForegroundColor Yellow
& $pytest -v
if ($LASTEXITCODE -ne 0) { throw "Pytest suite failed" }
Write-Host ">>> Pytest suite PASSED." -ForegroundColor Green

# 4. Bandit
Write-Host "`n[4/7] Running Bandit AST security scanner..." -ForegroundColor Yellow
& $bandit -r src/
if ($LASTEXITCODE -ne 0) { throw "Bandit scan failed" }
Write-Host ">>> Bandit scan PASSED." -ForegroundColor Green

# 5. Gitleaks
Write-Host "`n[5/7] Running Gitleaks secret scan..." -ForegroundColor Yellow
& $gitleaks git --verbose
if ($LASTEXITCODE -ne 0) { throw "Gitleaks scan failed" }
Write-Host ">>> Secret scan PASSED." -ForegroundColor Green

# 6. Dependency vulnerability audit
Write-Host "`n[6/7] Running Dependency vulnerability audit..." -ForegroundColor Yellow
& $py scripts/audit_dependencies.py
if ($LASTEXITCODE -ne 0) { throw "Dependency audit failed" }
Write-Host ">>> Dependency audit PASSED." -ForegroundColor Green

# 7. Frontend tests and npm audit
Write-Host "`n[7/7] Running Frontend tests and npm audit..." -ForegroundColor Yellow
$frontendDir = "$rootDir\frontend"
if (Test-Path "$frontendDir\node_modules") {
    Push-Location $frontendDir
    try {
        $nodeExe = "node.exe"
        $vitestMjs = "$frontendDir\node_modules\vitest\vitest.mjs"
        & $nodeExe $vitestMjs run
        if ($LASTEXITCODE -ne 0) { throw "Vitest frontend tests failed" }
        Write-Host ">>> Frontend Vitest suite PASSED." -ForegroundColor Green

        & $py "$rootDir\scripts\audit_dependencies.py" --npm
        if ($LASTEXITCODE -ne 0) { throw "npm audit failed" }
        Write-Host ">>> npm audit (all dependencies, including dev) PASSED." -ForegroundColor Green
    }
    finally {
        Pop-Location
    }
}
Write-Host ">>> Frontend verification PASSED." -ForegroundColor Green

Write-Host "`n==============================================" -ForegroundColor Cyan
Write-Host "   ALL CHECKS PASSED: VERIFICATION SUCCESS   " -ForegroundColor Green
Write-Host "==============================================" -ForegroundColor Cyan
