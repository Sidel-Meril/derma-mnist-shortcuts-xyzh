#!/bin/bash
# Overnight queue: E5 (strong aug), E6 (imbalance without WRS), E7 (ResNet-18 + aug).
HERE="$(cd "$(dirname "$0")" && pwd)"
run() {  # worktree, args
  echo "=== $(date '+%F %T') start [$1] ${*:2}"
  (cd "$HERE/$1" && uv run python ../../results/night_variants.py "${@:2}") || echo "=== FAILED [$1] ${*:2}"
}
C=convnext-tiny-wrs-ce-loss-128-c
R=resnet-50-wrs-ce-loss-128-c
for s in 7 8 9; do run $C --tag E5 --seed $s --aug strong; done
for s in 7 8 9; do run $C --tag E6 --seed $s --aug dihedral --sampler shuffle --loss ce; done
for s in 7 8 9; do run $C --tag E6 --seed $s --aug dihedral --sampler shuffle --loss ce_w; done
for s in 7 8 9; do run $R --tag E7 --seed $s --aug dihedral; done
for s in 8 9; do run $R --tag E7 --seed $s --aug none; done
echo "=== $(date '+%F %T') all done"
