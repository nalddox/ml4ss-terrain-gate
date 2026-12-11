#!/usr/bin/env bash
# Reproduce every project result, figure and receipt from the committed cache (CPU only, offline).
#
# Usage (from any directory, inside the ece532-project-fall2026 environment):
#   bash src/reproduce.sh
# Override the interpreter with PYTHON=/path/to/python. Runs the RFP reproduction gate (tests, smoke run,
# full evaluation, strict receipt validation), then the figures. The full run takes about 16 min on CPU.
# Rebuilding the cache from the GND bags is separate and optional (README, src/build_cache.py).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

step() { printf '\n==> %s\n' "$*"; }

step "Environment"
"$PY" --version

step "Tests"
"$PY" -m pytest -q

step "Smoke run (experiments/smoke)"
"$PY" -m src.run --config config/smoke.yaml --device cpu

step "Full CPU run and evaluation (experiments/cpu)"
"$PY" -m src.evaluate --config config/cpu.yaml --device cpu --rerun

step "Receipt (strict)"
"$PY" -m utilities.verification.validate --strict experiments/receipt.json

step "Figures (analysis/figures)"
"$PY" -m analysis.plot_figures --poster --out experiments/cpu

step "Report tables and numbers (report/tables)"
"$PY" -m analysis.report_tables --out experiments/cpu

step "Result hashes"
sha256sum experiments/cpu/results.json experiments/cpu/metrics.json experiments/receipt.json
