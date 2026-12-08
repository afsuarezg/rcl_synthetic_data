#!/bin/bash
#
# =============================================================================
# Post-processing backfill: build the analysis/ and graphs/ folders on Sherlock.
# =============================================================================
#
# What this does, in one paragraph:
#   The sweep job (slurm/main_job.sh) leaves behind the per-spec estimates and
#   the rollup CSVs under
#       /oak/stanford/groups/polinsky/rcl_synthetic_data/output/seed_0/iv_local_quadratic/specs/
#   but it does NOT run the three post-estimation modules. This script runs
#   them, in dependency order, against that existing OAK tree:
#       0) checkout -f -B $GIT_REF  -> force code to origin/$GIT_REF first
#                                      (default add-solve-diagnostics; skip with GIT_PULL=0)
#       1) compute_elasticities.py  -> elasticities_detail.csv,
#                                       post_estimation_summary.csv (per iv) and
#                                       truth_elasticities.csv /
#                                       truth_post_estimation.csv (per seed)
#       2) analyze_specs.py         -> output/seed_0/iv_local_quadratic/analysis/NN_*.txt
#       3) plot_specs.py            -> output/seed_0/iv_local_quadratic/graphs/NN_*.png
#   All outputs land in place under the same OAK directory.
#
# THE ONE GOTCHA — the --root path:
#   These three scripts default --root to output/multiple_specs, but the sweep
#   on Sherlock writes to output/seed_0/... directly (no multiple_specs level).
#   discover() globs `<root>/seed_*`, so --root must point at the parent of the
#   seed_* dirs, i.e. ./output. Passing the wrong root makes the scripts find
#   nothing and exit 0 silently — see the precondition check below.
#
# How to submit (from anywhere on Sherlock):
#       sbatch slurm/postprocess.sbatch
#
#   This operates IN PLACE on the existing OAK working copy. It force-checks-out
#   origin/$GIT_REF first (default add-solve-diagnostics) so the job always runs
#   the intended code regardless of which branch the clone was left on. That
#   discards uncommitted edits to tracked files; output/ is gitignored, so
#   generated data is never touched. Skip syncing with GIT_PULL=0, or point at a
#   different branch with GIT_REF=<branch>.
#   Note: a subsequent `sbatch slurm/main_job.sh` does `git reset --hard`, which
#   would discard this file if it isn't committed to the repo. Commit + push it
#   if you want it to survive the next sweep submission.
# =============================================================================

#SBATCH --job-name=blp-postproc            # name shown in `squeue`
#SBATCH --output=blp_postproc.%j.out       # stdout file (%j = SLURM job id)
#SBATCH --error=blp_postproc.%j.err        # stderr file
#SBATCH --time=04:00:00                    # max wallclock
#SBATCH -p normal                          # partition / queue
#SBATCH -c 4                               # CPU cores (single node)
#SBATCH --mem=16GB                         # total RAM

set -euo pipefail

# Where the working copy + data live on Sherlock. Same default as main_job.sh.
# Override on the command line if you put the repo elsewhere:
#     sbatch --export=PROJECT_DIR=$HOME/rcl_synthetic_data slurm/postprocess.sbatch
PROJECT_DIR="${PROJECT_DIR:-/oak/stanford/groups/polinsky/rcl_synthetic_data}"

# The seed_* parent. The scripts' default (output/multiple_specs) is WRONG for
# this layout; ./output is correct because the sweep writes output/seed_0/...
ROOT="${ROOT:-output}"

cd "$PROJECT_DIR"

# Sync code: force the working copy onto the branch/ref this job should run, so
# post-processing uses the intended plot_specs.py / analyze_specs.py rather than
# "whatever the OAK clone happened to have checked out".
#
# Why not `git pull --ff-only`? pull only merges into the CURRENTLY checked-out
# branch. If OAK sits on a different branch (e.g. master), the fetch updates the
# remote-tracking ref but the working-tree files never move, so the job silently
# runs stale code -- this exact failure produced an old-line-number traceback
# even after a "successful" pull. `git checkout -f -B` makes the synced result
# independent of whatever branch was previously checked out.
#
#   GIT_REF    -- branch (or ref) to run; default add-solve-diagnostics:
#                   sbatch --export=GIT_REF=master slurm/postprocess.sbatch
#   GIT_PULL=0 -- skip syncing entirely, to run hand-edited local code:
#                   sbatch --export=GIT_PULL=0 slurm/postprocess.sbatch
#
# Destructive: this discards uncommitted edits to *tracked* files (the same
# assumption main_job.sh already makes with its `git reset --hard`). output/ is
# gitignored, so generated data is never touched. Overwriting this very script
# mid-run is safe -- sbatch executes a snapshot copied at submit time, not the
# file on disk.
GIT_REF="${GIT_REF:-add-solve-diagnostics}"
if [ "${GIT_PULL:-1}" != "0" ]; then
    echo "[$(date -Iseconds)] syncing $PROJECT_DIR -> origin/$GIT_REF"
    git fetch origin --quiet --prune
    if ! git rev-parse --verify --quiet "origin/$GIT_REF" >/dev/null; then
        echo "ERROR: origin/$GIT_REF not found after fetch." >&2
        echo "       Set GIT_REF to a branch that has been pushed to origin." >&2
        exit 1
    fi
    git checkout -f -B "$GIT_REF" "origin/$GIT_REF"
    echo "[$(date -Iseconds)] now at $(git rev-parse --short HEAD) on branch $(git rev-parse --abbrev-ref HEAD)"
fi

# Make the repo's flat modules (specs_io.py, ...) importable. pyproject.toml
# declares a [project], so uv treats the repo as a package and does NOT put the
# repo root on sys.path; on Sherlock `python -c "import specs_io"` and the three
# scripts below would then fail with ModuleNotFoundError (cwd isn't auto-added
# to sys.path there, unlike a default local shell). Setting PYTHONPATH fixes the
# import for the precondition check AND all three scripts.
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"

# uv on PATH (sbatch runs a non-login shell, so .bashrc may not have sourced it).
if ! command -v uv >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$HOME/.local/bin/env"
fi

# Modern GCC so any source-build fallbacks (matplotlib's contourpy) can compile.
ml gcc/12.4.0 2>/dev/null || ml gcc/10.1.0 2>/dev/null || ml gcc

uv sync --quiet      # refresh .venv/ to match uv.lock; no-op if up to date

# -----------------------------------------------------------------------------
# PRECONDITION — prove discover() actually sees the sweep before the expensive
# elasticity recompute. An empty list means specs_summary_long.csv is missing
# (the sweep's aggregation step never ran), and all three scripts would no-op.
# Fix by re-running the sweep / aggregation first:
#     uv run python run_specs.py --seed 0 --iv-mode local_quadratic --n-starts <N>
#   or  sbatch slurm/aggregate_specs.sbatch
# -----------------------------------------------------------------------------
echo "[$(date -Iseconds)] checking discover('$ROOT') ..."
FOUND=$(uv run python -c "import specs_io as s, pathlib as p; print(len(list(s.discover(p.Path('$ROOT')))))")
echo "[$(date -Iseconds)] discover() found $FOUND populated (seed,iv) sweep(s)"
if [ "$FOUND" -eq 0 ]; then
    echo "ERROR: no sweep with specs_summary_long.csv under '$ROOT'." >&2
    echo "       Run run_specs.py (or aggregate_specs.sbatch) first." >&2
    exit 1
fi

# -----------------------------------------------------------------------------
# STEP 1 / 3 — Elasticities + merger post-estimation (prerequisite for the
# elasticity analyses/plots, 20-35). Skips work whose CSVs already exist;
# pass --force to recompute.
# -----------------------------------------------------------------------------
echo "[$(date -Iseconds)] STEP 1/3 compute_elasticities.py"
uv run python compute_elasticities.py --root "$ROOT"

# -----------------------------------------------------------------------------
# STEP 2 / 3 — Text analysis reports -> <seed>/iv_*/analysis/NN_*.txt
# -----------------------------------------------------------------------------
echo "[$(date -Iseconds)] STEP 2/3 analyze_specs.py"
uv run python analyze_specs.py --root "$ROOT"

# -----------------------------------------------------------------------------
# STEP 3 / 3 — Figures -> <seed>/iv_*/graphs/NN_*.png
# -----------------------------------------------------------------------------
echo "[$(date -Iseconds)] STEP 3/3 plot_specs.py"
uv run python plot_specs.py --root "$ROOT"

echo "[$(date -Iseconds)] done."
echo "analysis: $PROJECT_DIR/$ROOT/seed_0/iv_local_quadratic/analysis/"
echo "graphs:   $PROJECT_DIR/$ROOT/seed_0/iv_local_quadratic/graphs/"
echo "pull both to your laptop with:"
echo "  rsync -avz asuarezg@login.sherlock.stanford.edu:'$PROJECT_DIR/$ROOT/seed_0/iv_local_quadratic/' \\"
echo "             './output/seed_0/iv_local_quadratic/' --include='analysis/***' --include='graphs/***' --exclude='*'"
