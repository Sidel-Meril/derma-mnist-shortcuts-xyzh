#!/bin/bash
# After run_night.sh: ResNet-18 seed 7 without augmentation through night_variants.py,
# to check that the script reproduces the team run (val macro F1 0.619).
while pgrep -f run_night.sh >/dev/null; do sleep 30; done
cd "$(dirname "$0")/resnet-50-wrs-ce-loss-128-c" || exit 1
echo "=== $(date '+%F %T') start [resnet-50-wrs-ce-loss-128-c] --tag E7 --seed 7 --aug none"
uv run python ../../results/night_variants.py --tag E7 --seed 7 --aug none || echo "=== FAILED E7 seed 7 none"
echo "=== $(date '+%F %T') night2 done"
