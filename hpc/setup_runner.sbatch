#!/bin/bash
#SBATCH --job-name=nm-runner-setup
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=setup-runner-%j.out

# Adds the four small packages the scientific runner needs (pydantic and its helpers) to an
# environment that setup.sbatch already created. CPU node only; no GPU, no model download.
#
#   cd hpc && sbatch setup_runner.sbatch
#
# * Does NOT modify .runtime/env: the packages go to .runtime/pydeps, which run.sbatch puts
#   on PYTHONPATH for the scientific runner only. Delete .runtime/pydeps to undo.
# * Same conventions as setup.sbatch: module load anaconda3/2024.06, caches inside .runtime/.
# * Safe to re-run (reinstalls the same pinned versions), then runs `neuromesh check-env`.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f run.sbatch ] || [ ! -f model_pipeline.py ]; then
  echo "Submit from the hpc/ folder of the checkout" >&2; exit 2
fi
ROOT="$PWD"
REPO_ROOT=$(cd .. && pwd)

# Keep package caches out of the limited home directory (as in setup.sbatch).
export CONDA_PKGS_DIRS="$ROOT/.runtime/conda-pkgs"
export PIP_CACHE_DIR="$ROOT/.runtime/pip"
export HF_HOME="$ROOT/.runtime/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$PIP_CACHE_DIR"
PY="${NEUROMESH_PYTHON:-$ROOT/.runtime/env/bin/python}"
TARGET="${NEUROMESH_PYDEPS:-$ROOT/.runtime/pydeps}"
if [ ! -x "$PY" ]; then
  echo "No environment at $PY. It is created by setup.sbatch; this script never creates one." >&2
  exit 1
fi

module load anaconda3/2024.06
echo "Job ${SLURM_JOB_ID:-none} | node $(hostname -s) | $("$PY" --version 2>&1) | target $TARGET"

# Versions tested together; typing-extensions (>= 4.16) comes from the existing env.
"$PY" -m pip install --no-deps --upgrade --target "$TARGET" \
  'pydantic==2.14.4' 'pydantic-core==2.50.5' 'annotated-types==0.8.0' 'typing-inspection==0.4.5'

export PYTHONPATH="$REPO_ROOT/src:$TARGET"
"$PY" -c "import pydantic, typing_extensions as t; print('pydantic', pydantic.VERSION, '| typing_extensions', t.__file__)"
if ! "$PY" -m neuromesh check-env --results-dir "$REPO_ROOT/results"; then
  echo "check-env found problems; read them above before running experiments" >&2
  exit 3
fi
echo "Ready. Example: MODEL=qwen8 TASK=consensus TOPOLOGY=er N_AGENTS=7 ROUNDS=10 SEED=0 sbatch run.sbatch"
