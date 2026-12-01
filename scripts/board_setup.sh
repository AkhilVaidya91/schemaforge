#!/usr/bin/env bash
# Set up an aarch64 Linux board (e.g. Qualcomm IQ-9075, Ubuntu 24.04): venv, CPU torch, the wheel, the model.
set -euo pipefail
WHEEL=${1:-$(ls dist/schemaforge-*-py3-none-any.whl | tail -1)}
python3 -m venv ~/sf-venv
source ~/sf-venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "$WHEEL[bench]"
schemaforge download
# performance governor for stable timings (needs root; skipped if unavailable)
if command -v cpupower >/dev/null; then sudo cpupower frequency-set -g performance || true; fi
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance | sudo tee "$g" >/dev/null || true; done
schemaforge prompts lint
