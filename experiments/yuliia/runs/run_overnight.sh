#!/bin/zsh
# Runs dvc repro + dvc push in the three worktrees, one after another.
# A run whose <name>.done file exists is skipped, so the script can be restarted.
# Log: runs/overnight.log; per-run output: runs/<name>.log
cd "${0:A:h}"
LOG=overnight.log
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a $LOG; }

for name in resnet-18-da-focal-loss-128-c resnet-50-wrs-ce-loss-128-c repro-resnet-50-wrs-ce-loss-128 convnext-tiny-wrs-ce-loss-128-c; do
  if [[ -f $name.done ]]; then
    log "skip $name (already done)"
    continue
  fi
  log "start $name: dvc repro"
  start=$SECONDS
  # The branch code reads .env only for S3, so export it for W&B too.
  if (cd $name && set -a && source <(tr -d '\r' < .env) && set +a && uv run dvc repro) >> $name.log 2>&1; then
    log "repro ok $name in $(( (SECONDS - start) / 60 )) min; dvc push"
    if (cd $name && set -a && source <(tr -d '\r' < .env) && set +a && uv run dvc push) >> $name.log 2>&1; then
      touch $name.done
      log "done $name"
    else
      log "PUSH FAILED $name (see $name.log)"
    fi
  else
    log "REPRO FAILED $name after $(( (SECONDS - start) / 60 )) min (see $name.log)"
  fi
done
log "all runs finished"
