#!/bin/bash
# Submit ONE experiment command as a short chain of 45-minute jobs; each job resumes the last.
#
#   cd hpc
#   JOBS=3 MODEL=qwen8 TASK=consensus TOPOLOGY=ba N_AGENTS=112 ROUNDS=10 SEED=2 ./submit_chain.sh
#
# * Counts every job you already have (pending + running, all sessions) and refuses to go
#   over MAX_JOBS (default 4, the submit limit observed on this account).
# * Job k+1 waits for job k (--dependency=afterok by default: a job that checkpoints before
#   the time limit exits 0, so the chain continues; a crash or a hard TIMEOUT stops it).
#   DEPENDENCY=afterany also continues after a hard TIMEOUT.
# * A job that finds the experiment already finished exits at once without loading the model.
# * Never resubmits itself; stops at the first sbatch error and lists what was accepted.
# Extra sbatch options can be given as arguments, e.g. ./submit_chain.sh -t 00:40:00
set -euo pipefail
cd "$(dirname "$0")"
JOBS="${JOBS:-2}"
MAX_JOBS="${MAX_JOBS:-4}"
DEPENDENCY="${DEPENDENCY:-afterok}"
case "$DEPENDENCY" in afterok|afterany) ;; *) echo "DEPENDENCY must be afterok or afterany" >&2; exit 2;; esac
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "JOBS must be a positive integer" >&2; exit 2; }
[ -n "${TASK:-}${TOPOLOGY:-}${CONFIG:-}" ] || { echo "set TASK and TOPOLOGY (or CONFIG); see README.md" >&2; exit 2; }

current=$(squeue -h -u "$USER" | wc -l)
if (( current + JOBS > MAX_JOBS )); then
  echo "refusing: you already have $current job(s) pending/running; $JOBS more would exceed MAX_JOBS=$MAX_JOBS" >&2
  squeue -u "$USER" >&2 || true
  exit 3
fi

prev=""
ids=()
for i in $(seq 1 "$JOBS"); do
  dep=()
  [ -n "$prev" ] && dep=(--dependency="$DEPENDENCY:$prev")
  if ! out=$(sbatch --parsable "${dep[@]}" "$@" run.sbatch); then
    echo "sbatch failed at segment $i; jobs already accepted: ${ids[*]:-none}" >&2
    exit 4
  fi
  prev="${out%%;*}"
  ids+=("$prev")
  echo "segment $i/$JOBS: job $prev ${dep[*]:-}"
done
echo "chain submitted: ${ids[*]}"
echo "monitor: squeue -u \"\$USER\"   |   after each job: neuromesh status (see README.md)"
