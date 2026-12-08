#!/bin/bash
# E4 variants, one after another: seed 7 (check), 8, 9, then seed 7 with augmentation.
cd "$(dirname "$0")/convnext-tiny-wrs-ce-loss-128-c" || exit 1
for args in "--seed 7" "--seed 8" "--seed 9" "--seed 7 --augment"; do
  echo "=== $(date '+%F %T') start $args"
  uv run python ../../results/e4_variants.py $args || echo "=== FAILED $args"
done
echo "=== $(date '+%F %T') all done"
