#!/bin/bash
# Overnight experiments for rows 5-6. Each experiment changes one thing.
# Results of each run are copied to results/<name>/ (outside the repo).
# Usage (from anywhere): bash run_overnight.sh

RESULTS="$(cd "$(dirname "$0")" && pwd)"
REPO="$RESULTS/../derma-mnist-shortcuts-xyzh"
# Relative to the repo: the path has no spaces, so the DVC command keeps it whole.
E1_PARAMS="../results/E1_resnet50_28px/best_params.json"
LOG="$RESULTS/overnight.log"

cd "$REPO" || exit 1
[ -f "$E1_PARAMS" ] || { echo "missing $E1_PARAMS"; exit 1; }

run_exp() {
    local name="$1"; shift
    local out="$RESULTS/$name"
    if [ -f "$out/DONE" ]; then
        echo "$(date '+%F %T') skip $name (already done)" | tee -a "$LOG"
        return
    fi
    echo "$(date '+%F %T') start $name: $*" | tee -a "$LOG"
    python3 "$RESULTS/set_tune_flags.py" dvc.yaml "$@" > /dev/null || {
        echo "$(date '+%F %T') FAILED to set flags for $name" | tee -a "$LOG"; return; }
    local started=$SECONDS
    if uv run --env-file .env dvc repro --downstream --force tune; then
        mkdir -p "$out"
        cp -R reports/*.json reports/plots reports/benchmark dvc.yaml dvc.lock "$out"/
        cp models/checkpoints/derma_cnn.pt "$out"/
        touch "$out/DONE"
        echo "$(date '+%F %T') done $name in $(( (SECONDS - started) / 60 )) min" | tee -a "$LOG"
    else
        echo "$(date '+%F %T') FAILED $name after $(( (SECONDS - started) / 60 )) min" | tee -a "$LOG"
    fi
}

# 1. Input size only: ResNet-50, 128 px, E1 optimizer settings.
run_exp E1b_resnet50_128px \
    --arch resnet50 --input-size 128 --class-weights none --sampler none \
    --n-trials 10 --epochs 30 --fixed-params "$E1_PARAMS"

# 2. Class weights in the loss, compared with E1b.
run_exp E3_resnet50_128px_class_weights \
    --arch resnet50 --input-size 128 --class-weights inverse --sampler none \
    --n-trials 10 --epochs 30 --fixed-params "$E1_PARAMS"

# 3. Balanced sampler, compared with E1b.
run_exp E4_resnet50_128px_balanced_sampler \
    --arch resnet50 --input-size 128 --class-weights none --sampler balanced \
    --n-trials 10 --epochs 30 --fixed-params "$E1_PARAMS"

# 4. ConvNeXt-Tiny, 128 px, own Optuna search (smaller budget), compared with E1b.
run_exp E2_convnext_tiny_128px \
    --arch convnext_tiny --input-size 128 --class-weights none --sampler none \
    --n-trials 6 --epochs 20

echo "$(date '+%F %T') all experiments finished" | tee -a "$LOG"
