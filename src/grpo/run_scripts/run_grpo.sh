#!/bin/bash
# Launch script for Stage-2 GRPO training.

set -e
cd "$(dirname "$0")/../../.."

# --- env --------------------------------------------------------------------
export DEBUG_MODE=${DEBUG_MODE:-true}
export LOG_PATH=${LOG_PATH:-./checkpoints/grpo/debug.log}
# Point these at local clones of the upstream tool repos. The wrappers
# fall back to a TTF baseline if either is unset or unreachable.
export ANYTEXT_REPO=${ANYTEXT_REPO:-}
export FONTDIFFUSER_REPO=${FONTDIFFUSER_REPO:-}

mkdir -p "$(dirname "$LOG_PATH")"

# --- run --------------------------------------------------------------------
torchrun \
    --nproc_per_node=${NPROC_PER_NODE:-8} \
    -m src.grpo.trainer \
    --config configs/training_args.yaml
