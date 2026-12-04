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
#   MODEL=qwen8 CONFIG=../configs/core.yaml,../configs/n112_s012.yaml SHARD=1/2 sbatch run.sbatch
#                                                    # several manifests, one after the other
#   MODEL=mock TASK=consensus TOPOLOGY=er DRY_RUN=1 bash run.sbatch       # validate, no GPU
#
# Bounded chain (opt-in): RESUBMIT=k lets the job submit ONE follow-up when it ends (which may
#   submit k-1 more, ...), with the sbatch options given in RESUBMIT_ARGS; it stops on a failure,
#   scancel, no progress, nothing left, or a follow-up already queued. Start one with
#   `RESUBMIT=k ./submit_chain.sh <sbatch options>` (see hpc/README.md).
#
# Legacy scripts (unchanged behaviour when TASK/TOPOLOGY/CONFIG are not set):
#   sbatch run.sbatch                                  # Qwen3-8B ring prototype (N=7, 1 round)
#   N_AGENTS=7 ROUNDS=10 sbatch run.sbatch             # ten-round prototype
#   SCRIPT=example_agents.py sbatch run.sbatch         # Solver/Critic demo
#
# Overrides (all optional): RESULTS_DIR, FORCE_NEW=1, FORCE_UNLOCK=1, BASELINE=0, REMOVAL,
#   BATCH_SIZE, MAX_RETRIES, SAFETY_MARGIN_S, MIN_VALID_RATE, SHARD, TIME_BUDGET_MIN, LIMIT,
#   RESUBMIT, RESUBMIT_ARGS, RESUBMIT_MIN_RUN_S, RESUBMIT_RETRY_S,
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
NM_PATH="$REPO_ROOT/src${PYDEPS:+:$PYDEPS}"
case "${PYTHONPATH:-}" in  # a RESUBMIT follow-up inherits it already set
  "$NM_PATH"|"$NM_PATH":*) ;;
  *) export PYTHONPATH="$NM_PATH${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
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
  IFS=', ' read -r -a CONFIG_LIST <<< "$CONFIG"  # one file, or several in order: a.yaml,b.yaml
  CONFIGS=()
  for c in "${CONFIG_LIST[@]}"; do
    [ -n "$c" ] || continue
    c=$(abspath "$c")
    [ -f "$c" ] || die "CONFIG file not found: $c"
    CONFIGS+=("$c")
  done
  [ "${#CONFIGS[@]}" -gt 0 ] || die "CONFIG names no file"
  [ -n "${SHARD:-}" ] && ARGS+=(--shard "$SHARD")
  CMD=(run "${CONFIGS[@]}" "${ARGS[@]}")
else
  [ -n "${TASK:-}" ] && [ -n "${TOPOLOGY:-}" ] || die "set both TASK and TOPOLOGY (or CONFIG=...)"
  CMD=(run-one --task "$TASK" --topology "$TOPOLOGY" --n "${N_AGENTS:-7}"
       --rounds "${ROUNDS:-10}" --seed "${SEED:-0}" "${ARGS[@]}")
  [ -n "${REMOVAL:-}" ] && CMD+=(--removal "$REMOVAL")
fi
CHECK=("${CMD[@]}" --dry-run)  # the same experiments, only listed (used by RESUBMIT below)
if [ -n "${LIMIT:-}" ]; then
  [ -n "${CONFIG:-}" ] || die "LIMIT works with CONFIG only"
  CMD+=(--limit "$LIMIT")
fi
echo "command: $PY -m neuromesh ${CMD[*]}"

RESUBMIT="${RESUBMIT:-0}"
[[ "$RESUBMIT" =~ ^[0-9]+$ ]] || die "RESUBMIT must be a whole number (follow-up jobs this chain may still submit)"
if [ "$RESUBMIT" = 0 ] || [ -z "${SLURM_JOB_ID:-}" ] || [ "$DRY_RUN" = 1 ]; then
  exec "$PY" -m neuromesh "${CMD[@]}"
fi

# ------------------------------------------------------------------ RESUBMIT: bounded chain
# Runs the command, then submits at most ONE follow-up job (afterany on this job, RESUBMIT-1,
# the sbatch options in RESUBMIT_ARGS) and only if: no SIGTERM (scancel or time limit), exit
# code 0 or 3 (3 = some experiments locked by another job), work left, progress made (fewer
# unfinished experiments, or at least RESUBMIT_MIN_RUN_S seconds of running) and no follow-up
# already queued. FORCE_NEW/FORCE_UNLOCK are never passed on.
MIN_RUN_S="${RESUBMIT_MIN_RUN_S:-1200}"
RETRY_S="${RESUBMIT_RETRY_S:-10}"  # pause before retrying squeue/sbatch (brief Slurm errors happen)
unfinished() {  # how many of this command's experiments are unfinished (reads status files only)
  local out
  out=$("$PY" -m neuromesh "${CHECK[@]}" 2>/dev/null) \
    || { sleep "$RETRY_S"; out=$("$PY" -m neuromesh "${CHECK[@]}" 2>/dev/null); } \
    || { echo "?"; return 0; }
  printf '%s\n' "$out" | awk '/^  \[[a-z_]+\] / { if ($1 != "[completed]" && $1 != "[invalid_output]") n++ } END { print n + 0 }'
}
successor_queued() {  # 0: a queued job already waits for this one; 1: none; 2: cannot tell
  local deps
  deps=$(squeue -h -u "${USER:-$(id -un)}" -o "%E" 2>/dev/null) \
    || { sleep "$RETRY_S"; deps=$(squeue -h -u "${USER:-$(id -un)}" -o "%E" 2>/dev/null); } \
    || return 2
  if printf '%s\n' "$deps" | grep -qE ":${SLURM_JOB_ID}([(_,?]|$)"; then return 0; fi
  return 1
}
submit_follow_up() {
  sbatch --parsable --dependency="afterany:$SLURM_JOB_ID" \
    --export="ALL,RESUBMIT=$next,FORCE_NEW=0,FORCE_UNLOCK=0" \
    "${EXTRA[@]}" "$HPC_DIR/run.sbatch" 2>&1
}
before=$(unfinished)
echo "resubmit: on, up to $RESUBMIT more job(s); $before unfinished experiment(s) at the start"
got_term=0
"$PY" -m neuromesh "${CMD[@]}" &
child=$!
trap 'kill -USR1 "$child" 2>/dev/null || true' USR1  # Slurm's warning (B:USR1) reaches only this shell
trap 'got_term=1; kill -TERM "$child" 2>/dev/null || true' TERM
t0=$SECONDS
while :; do
  rc=0; wait "$child" || rc=$?
  if [ "$rc" -gt 128 ] && kill -0 "$child" 2>/dev/null; then continue; fi  # a signal arrived
  break
done
if [ "$rc" -gt 128 ]; then late=0; wait "$child" 2>/dev/null || late=$?; [ "$late" = 127 ] || rc=$late; fi
# Python stops on its own deadline about when Slurm's USR1 warning comes: from now on ignore
# USR1 (its default action would kill this shell before the follow-up is submitted).
trap '' USR1
trap 'got_term=1' TERM
ran=$(( SECONDS - t0 ))
after=$(unfinished)
echo "resubmit: exit code $rc after ${ran}s; $after unfinished experiment(s) (was $before)"
reason=""
if [ "$got_term" = 1 ]; then reason="the job was cancelled or reached its time limit (SIGTERM)"
elif [ "$rc" != 0 ] && [ "$rc" != 3 ]; then reason="exit code $rc"
elif [ "$before" = "?" ] || [ "$after" = "?" ]; then reason="could not list the unfinished experiments"
elif [ "$after" = 0 ]; then reason="nothing left to run"
elif [ "$after" -ge "$before" ] && [ "$ran" -lt "$MIN_RUN_S" ]; then reason="no progress in this job"
else
  q=0; successor_queued || q=$?
  if [ "$q" = 0 ]; then reason="a follow-up job is already queued"
  elif [ "$q" = 2 ]; then reason="could not check the queue (squeue failed)"; fi
fi
[ "$got_term" = 1 ] && reason="the job was cancelled or reached its time limit (SIGTERM)"
if [ -z "$reason" ]; then
  read -r -a EXTRA <<< "${RESUBMIT_ARGS:-}"
  next=$(( RESUBMIT - 1 ))
  cd "$START_DIR"
  if out=$(submit_follow_up); then
    echo "resubmit: submitted follow-up job ${out%%;*} (it may submit $next more)"
  else
    # an sbatch error does not prove the job was refused: look before trying once more
    sleep "$RETRY_S"
    q=0; successor_queued || q=$?
    if [ "$q" = 0 ]; then
      echo "resubmit: sbatch reported an error, but the follow-up is queued: $out"
    elif [ "$q" = 1 ] && [ "$got_term" = 0 ] && out2=$(submit_follow_up); then
      echo "resubmit: submitted follow-up job ${out2%%;*} on the second try (first: $out)"
    else
      echo "resubmit: sbatch refused the follow-up, so the chain ends here: $out"
    fi
  fi
else
  echo "resubmit: the chain ends here: $reason"
fi
exit "$rc"
