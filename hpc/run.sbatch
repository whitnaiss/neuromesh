#!/bin/bash
#SBATCH --job-name=nm-agents
#SBATCH --partition=sharing
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=run-%j.out
#SBATCH --signal=B:USR1@180

# NeuroMesh launcher. Submit from the hpc/ folder of your checkout (or give its path).
#
# Scientific runner (any task x topology x size x seed; resumes if incomplete, skips if done):
#   MODEL=qwen8 TASK=consensus TOPOLOGY=ws N_AGENTS=7 ROUNDS=10 SEED=0 sbatch run.sbatch
#   MODEL=qwen8 TASK=aggregation TOPOLOGY=ba N_AGENTS=112 SEED=0 REMOVAL=targeted:0.3 sbatch run.sbatch
#   MODEL=qwen8 CONFIG=../configs/core.yaml SHARD=1/4 sbatch run.sbatch   # a sequential manifest
#   MODEL=mock TASK=consensus TOPOLOGY=er DRY_RUN=1 bash run.sbatch       # validate, no GPU
#
# Legacy scripts (unchanged behaviour when TASK/TOPOLOGY/CONFIG are not set):
#   sbatch run.sbatch                                  # Qwen3-8B ring prototype (N=7, 1 round)
#   N_AGENTS=7 ROUNDS=10 sbatch run.sbatch             # ten-round prototype
#   SCRIPT=example_agents.py sbatch run.sbatch         # Solver/Critic demo
#
# Overrides (all optional): RESULTS_DIR, FORCE_NEW=1, FORCE_UNLOCK=1, BASELINE=0, REMOVAL,
#   BATCH_SIZE, MAX_RETRIES, SAFETY_MARGIN_S, MIN_VALID_RATE, SHARD, TIME_BUDGET_MIN,
#   NEUROMESH_PYTHON, NEUROMESH_RUNTIME_DIR, NEUROMESH_MODELS_DIR, NEUROMESH_HF_HOME,
#   NEUROMESH_PYDEPS, NEUROMESH_MODULES, NEUROMESH_HPC_DIR.
# Partition/GPU/time: pass them to sbatch, e.g. `sbatch -t 00:30:00 run.sbatch`.
# See hpc/README.md. Never run setup.sbatch just to use this launcher.
set -euo pipefail

die() { echo "ERROR: $*" >&2; exit 2; }

# ------------------------------------------------------------------ locate the checkout
find_hpc_dir() {
  if [ -n "${NEUROMESH_HPC_DIR:-}" ]; then (cd "$NEUROMESH_HPC_DIR" && pwd); return; fi
  local cmd=""
  if [ -n "${SLURM_JOB_ID:-}" ] && command -v scontrol >/dev/null 2>&1; then
    cmd=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p' | head -n 1)
  fi
  if [ -n "$cmd" ] && [ -f "$cmd" ] && [ -f "$(dirname "$cmd")/model_pipeline.py" ]; then
    (cd "$(dirname "$cmd")" && pwd); return
  fi
  local base="${SLURM_SUBMIT_DIR:-$PWD}" d
  for d in "$base" "$base/hpc"; do
    if [ -f "$d/run.sbatch" ] && [ -f "$d/model_pipeline.py" ]; then (cd "$d" && pwd); return; fi
  done
  return 1
}
HPC_DIR=$(find_hpc_dir) || die "cannot find the hpc/ folder: submit from <repo>/hpc or set NEUROMESH_HPC_DIR"
REPO_ROOT=$(cd "$HPC_DIR/.." && pwd)
START_DIR="$PWD"  # where sbatch was run; relative paths given by the user mean this folder
abspath() { case "$1" in ""|/*) echo "$1" ;; *) echo "$START_DIR/$1" ;; esac; }
cd "$HPC_DIR"
ROOT="$HPC_DIR"   # name used by the original script

RUNTIME_DIR=$(abspath "${NEUROMESH_RUNTIME_DIR:-$HPC_DIR/.runtime}")
PY=$(abspath "${NEUROMESH_PYTHON:-$RUNTIME_DIR/env/bin/python}")
NEUROMESH_MODELS_DIR=$(abspath "${NEUROMESH_MODELS_DIR:-$HPC_DIR/models}")
HF_HOME=$(abspath "${NEUROMESH_HF_HOME:-$RUNTIME_DIR/huggingface}")
export NEUROMESH_MODELS_DIR HF_HOME
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"        # weights are local; never download here
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export MODEL="${MODEL:-qwen8}"
DRY_RUN="${DRY_RUN:-0}"

if [ -n "${TASK:-}${TOPOLOGY:-}${CONFIG:-}" ]; then MODE=experiment; else MODE=script; fi

echo "NeuroMesh | job ${SLURM_JOB_ID:-none} | node $(hostname -s) | mode $MODE | MODEL=$MODEL"
echo "checkout: $REPO_ROOT (git $(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "python: $PY | models: $NEUROMESH_MODELS_DIR"

[ -x "$PY" ] || die "no Python at $PY. Point NEUROMESH_PYTHON (or NEUROMESH_RUNTIME_DIR) at an existing environment; see hpc/README.md"
case "$MODEL" in
  mock|mock-faulty|ollama:*) ;;
  *) [ -f "$NEUROMESH_MODELS_DIR/$MODEL/config.json" ] || die "model $MODEL not found in $NEUROMESH_MODELS_DIR (set NEUROMESH_MODELS_DIR to the folder with your weights; see hpc/README.md)";;
esac

MODULES="${NEUROMESH_MODULES-anaconda3/2024.06}"
if [ -n "$MODULES" ] && type module >/dev/null 2>&1; then
  # shellcheck disable=SC2086
  module load $MODULES
fi
if [ -n "${SLURM_JOB_ID:-}" ]; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
  echo "time left in allocation: $(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null || echo unknown)"
fi

# ------------------------------------------------------------------ legacy scripts
if [ "$MODE" = script ]; then
  SCRIPT="${SCRIPT:-prototype_network.py}"
  export N_AGENTS="${N_AGENTS:-7}"
  export ROUNDS="${ROUNDS:-1}"
  export BASELINE="${BASELINE:-1}"
  [ -f "$ROOT/$SCRIPT" ] || die "missing Python script: $ROOT/$SCRIPT"
  echo "Python script: $SCRIPT (legacy mode)"
  if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN: would exec $PY $ROOT/$SCRIPT"; exit 0; fi
  trap '' USR1  # legacy scripts keep running to the time limit, exactly as before
  exec "$PY" "$ROOT/$SCRIPT"
fi

# ------------------------------------------------------------------ scientific runner
[ -z "${SCRIPT:-}" ] || die "SCRIPT selects a legacy script; do not combine it with TASK/TOPOLOGY/CONFIG"
PYDEPS=$(abspath "${NEUROMESH_PYDEPS:-$RUNTIME_DIR/pydeps}")  # made by setup_runner.sbatch
export PYTHONPATH="$REPO_ROOT/src${PYDEPS:+:$PYDEPS}${PYTHONPATH:+:$PYTHONPATH}"
if ! missing=$("$PY" - <<'PYCHECK'
import importlib.util
missing = [m for m in ("networkx", "numpy", "pydantic", "yaml") if importlib.util.find_spec(m) is None]
print(" ".join(missing))
raise SystemExit(1 if missing else 0)
PYCHECK
); then
  die "the Python at $PY is missing: $missing (looked also in $PYDEPS). Run 'sbatch setup_runner.sbatch' once from hpc/ (CPU job; adds pydantic without touching the env). See hpc/README.md. Do not run setup.sbatch for this."
fi

ARGS=(--model "$MODEL" --results-dir "$(abspath "${RESULTS_DIR:-$REPO_ROOT/results}")")
[ "${FORCE_NEW:-0}" = 1 ] && ARGS+=(--force-new)
[ "${FORCE_UNLOCK:-0}" = 1 ] && ARGS+=(--force-unlock)
[ "${BASELINE:-1}" = 0 ] && ARGS+=(--no-baseline)
[ -n "${BATCH_SIZE:-}" ] && ARGS+=(--batch-size "$BATCH_SIZE")
[ -n "${MAX_RETRIES:-}" ] && ARGS+=(--max-retries "$MAX_RETRIES")
ARGS+=(--safety-margin-s "${SAFETY_MARGIN_S:-180}")
[ -n "${MIN_VALID_RATE:-}" ] && ARGS+=(--min-valid-rate "$MIN_VALID_RATE")
[ -n "${TIME_BUDGET_MIN:-}" ] && ARGS+=(--time-budget-min "$TIME_BUDGET_MIN")
[ "${ALLOW_UNVALIDATED_MODEL:-0}" = 1 ] && ARGS+=(--allow-unvalidated-model)
[ "$DRY_RUN" = 1 ] && ARGS+=(--dry-run)

if [ -n "${CONFIG:-}" ]; then
  [ -z "${TASK:-}${TOPOLOGY:-}" ] || die "use either CONFIG or TASK/TOPOLOGY, not both"
  CONFIG=$(abspath "$CONFIG")
  [ -f "$CONFIG" ] || die "CONFIG file not found: $CONFIG"
  [ -n "${SHARD:-}" ] && ARGS+=(--shard "$SHARD")
  CMD=(run "$CONFIG" "${ARGS[@]}")
else
  [ -n "${TASK:-}" ] && [ -n "${TOPOLOGY:-}" ] || die "set both TASK and TOPOLOGY (or CONFIG=...)"
  CMD=(run-one --task "$TASK" --topology "$TOPOLOGY" --n "${N_AGENTS:-7}"
       --rounds "${ROUNDS:-10}" --seed "${SEED:-0}" "${ARGS[@]}")
  [ -n "${REMOVAL:-}" ] && CMD+=(--removal "$REMOVAL")
fi
echo "command: $PY -m neuromesh ${CMD[*]}"
exec "$PY" -m neuromesh "${CMD[@]}"
