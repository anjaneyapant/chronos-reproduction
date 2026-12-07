#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for mode in mixed synthetic real; do
 python -u project.py train --name "$mode" --mode "$mode" --steps 50000 --batch 32 --context 512 --lr 0.0003 --interval 500 --val-batches 10 --resume 2>&1 | tee "${mode}.log"
done
python -u project.py evaluate --limit 100 --samples 100 2>&1 | tee evaluation_final.log
