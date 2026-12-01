#!/usr/bin/env bash
# Thread / dtype / int8 sweeps (micro) and the full benchmark, pinned to the big cores.
set -euo pipefail
source ~/sf-venv/bin/activate
DEVICE=${DEVICE:-iq9075}
CORES=${CORES:-0-7}
taskset -c "$CORES" schemaforge bench --suite full --device "$DEVICE" --out results
echo "report: results/$DEVICE.md"
# API check
(taskset -c "$CORES" schemaforge serve --port 8000 &) ; sleep 40
curl -s localhost:8000/health
