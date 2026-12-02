#!/bin/bash
#SBATCH --job-name=nm-backup
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --output=backup-%j.out

# Copy NeuroMesh results, job logs and the documentation to Google Drive with rclone, from a
# CPU node (needs an rclone remote that is already configured, e.g. `gdrive:`).
#
#   cd hpc && sbatch backup_to_drive.sbatch                    # -> gdrive:neuromesh/explorer
#   RCLONE_REMOTE=gdrive: RCLONE_DEST=neuromesh/explorer sbatch backup_to_drive.sbatch
#
# What goes where (inside the destination):
#   results/      <- <repo>/results/          (every experiment folder)
#   slurm-logs/   <- hpc/*.out                (job logs, top level of hpc/ only)
#   docs/         <- DOCUMENTATION.md, EXPLANATION.md, hpc/README.md, legacy/README.md
#
# Safe to re-run: `rclone copy` only adds or updates files and never deletes anything on the
# Drive. On the first run it writes a marker file; it refuses to write into an existing folder
# without that marker, so it cannot overwrite a folder it did not create. Ends with
# `rclone check` (sizes and checksums of every results file).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f run.sbatch ] || [ ! -f model_pipeline.py ]; then
  echo "Submit from the hpc/ folder of the checkout" >&2; exit 2
fi
REPO_ROOT=$(cd .. && pwd)
REMOTE="${RCLONE_REMOTE:-gdrive:}"
DEST="${REMOTE}${RCLONE_DEST:-neuromesh/explorer}"
MARKER=".neuromesh-backup"

module load "${RCLONE_MODULE:-rclone/1.72.0}"
echo "Job ${SLURM_JOB_ID:-none} | node $(hostname -s) | $(rclone version | head -n 1) | to $DEST"
if ! rclone listremotes | grep -qx "$REMOTE"; then
  echo "rclone remote $REMOTE is not configured (rclone listremotes)" >&2; exit 1
fi

existing=$(rclone lsf "$DEST" --max-depth 1 2>/dev/null || true)
if [ -n "$existing" ] && ! grep -qx "$MARKER" <<<"$existing"; then
  echo "refusing: $DEST already exists and was not created by this script; choose RCLONE_DEST" >&2
  exit 3
fi
echo "made by hpc/backup_to_drive.sbatch (rclone copy; never deletes)" | rclone rcat "$DEST/$MARKER"

echo "== results"
if [ -d "$REPO_ROOT/results" ]; then
  rclone copy "$REPO_ROOT/results" "$DEST/results" -v
fi
echo "== job logs (this job's own log is still being written, so it is copied next time)"
# Filter rules apply in order, first match wins (mixing --include/--exclude is unordered).
rclone copy "$REPO_ROOT/hpc" "$DEST/slurm-logs" --max-depth 1 \
  --filter "- backup-${SLURM_JOB_ID:-none}.out" --filter "+ *.out" --filter "- *" -v
echo "== docs"
for pair in "DOCUMENTATION.md:DOCUMENTATION.md" "EXPLANATION.md:EXPLANATION.md" \
            "hpc/README.md:hpc-README.md" "legacy/README.md:legacy-README.md"; do
  src="$REPO_ROOT/${pair%%:*}"
  if [ -f "$src" ]; then rclone copyto "$src" "$DEST/docs/${pair##*:}" -v; fi
done

echo "== verify: every results file present with the same size and checksum"
if [ -d "$REPO_ROOT/results" ]; then
  rclone check "$REPO_ROOT/results" "$DEST/results" --one-way
fi
echo "== now on the Drive"
rclone tree "$DEST" --level 4
echo "Backup finished: $DEST"
