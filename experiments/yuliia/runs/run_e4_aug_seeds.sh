#!/bin/bash
# E4a with seeds 8 and 9 (seed 7 is done).
cd "$(dirname "$0")/convnext-tiny-wrs-ce-loss-128-c" || exit 1
for args in "--seed 8 --augment" "--seed 9 --augment"; do
  echo "=== $(date '+%F %T') start $args"
  uv run python ../../results/e4_variants.py $args || echo "=== FAILED $args"
done
echo "=== $(date '+%F %T') all done"
