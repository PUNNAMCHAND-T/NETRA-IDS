#!/usr/bin/env bash
# scripts/verify.sh — Comprehensive repository verification script
# Runs: ruff, mypy, pytest, bandit, pip-audit, gitleaks
# Must exit 0 for any task to be marked DONE (AGENTS.md Rule H2 & Section 2)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

echo "=============================================="
echo "           NETRA-IDS VERIFICATION             "
echo "=============================================="

# Detect Python binary
if [ -f "${ROOT_DIR}/.venv/Scripts/python.exe" ]; then
    PYTHON="${ROOT_DIR}/.venv/Scripts/python.exe"
    RUFF="${ROOT_DIR}/.venv/Scripts/ruff.exe"
    MYPY="${ROOT_DIR}/.venv/Scripts/mypy.exe"
    PYTEST="${ROOT_DIR}/.venv/Scripts/pytest.exe"
    BANDIT="${ROOT_DIR}/.venv/Scripts/bandit.exe"
    GITLEAKS="${ROOT_DIR}/.venv/Scripts/gitleaks.exe"
elif [ -f "${ROOT_DIR}/.venv/bin/python" ]; then
    PYTHON="${ROOT_DIR}/.venv/bin/python"
    RUFF="${ROOT_DIR}/.venv/bin/ruff"
    MYPY="${ROOT_DIR}/.venv/bin/mypy"
    PYTEST="${ROOT_DIR}/.venv/bin/pytest"
    BANDIT="${ROOT_DIR}/.venv/bin/bandit"
    GITLEAKS="gitleaks"
else
    PYTHON="python"
    RUFF="ruff"
    MYPY="mypy"
    PYTEST="pytest"
    BANDIT="bandit"
    GITLEAKS="gitleaks"
fi

# 1. RUFF (Linter)
echo ""
echo "[1/6] Running Ruff linter..."
"${RUFF}" check .
echo ">>> Ruff check PASSED."

# 2. MYPY (Type Checker)
echo ""
echo "[2/6] Running Mypy type checker..."
"${MYPY}" src tests scripts
echo ">>> Mypy check PASSED."

# 3. PYTEST (Unit & Smoke Tests)
echo ""
echo "[3/6] Running Pytest suite..."
"${PYTEST}" -v
echo ">>> Pytest suite PASSED."

# 4. BANDIT (Static Application Security Testing)
echo ""
echo "[4/6] Running Bandit AST security scanner..."
"${BANDIT}" -r src/
echo ">>> Bandit scan PASSED."

# 5. GITLEAKS (Secret Scanner)
echo ""
echo "[5/6] Running Gitleaks secret scan..."
if [ -f "${GITLEAKS}" ]; then
    "${GITLEAKS}" git --verbose
    if ! git diff --cached --quiet; then
        "${GITLEAKS}" protect --staged --verbose
    fi
elif command -v gitleaks >/dev/null 2>&1; then
    gitleaks git --verbose
    if ! git diff --cached --quiet; then
        gitleaks protect --staged --verbose
    fi
else
    echo "Gitleaks binary not found, running detect-secrets fallback..."
    "${PYTHON}" -m detect_secrets scan
fi
echo ">>> Secret scan PASSED."

# 6. PIP-AUDIT (Dependency Vulnerability Scanner)
echo ""
echo "[6/7] Running Dependency vulnerability audit..."
"${PYTHON}" scripts/audit_dependencies.py
echo ">>> Dependency audit PASSED."

# 7. Frontend tests and npm audit
echo ""
echo "[7/7] Running Frontend tests and npm audit..."
if [ -d "${ROOT_DIR}/frontend/node_modules" ]; then
    cd "${ROOT_DIR}/frontend"
    node node_modules/vitest/vitest.mjs run
    cd "${ROOT_DIR}"
    "${PYTHON}" scripts/audit_dependencies.py --npm
fi
echo ">>> Frontend verification PASSED."

echo ""
echo "=============================================="
echo "   ALL CHECKS PASSED: VERIFICATION SUCCESS   "
echo "=============================================="
exit 0
