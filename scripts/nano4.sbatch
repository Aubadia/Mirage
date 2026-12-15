#!/bin/bash
#SBATCH --account=ACD115198
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=4:00:00
#SBATCH --signal=B:USR1@180

mirage_python=${MIRAGE_LAUNCHER_PYTHON-.venv/bin/python}
source "$HOME/.bashrc"
set -eo pipefail
echo "========================================"
echo "Start Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
START_TIME=$(date +%s)

finish() {
    END_TIME=$(date +%s)
    echo "========================================"
    echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "Total Cost: $((END_TIME - START_TIME)) s"
    echo "========================================"
}
trap finish EXIT

# Submit from the selected checkout. Never pick up a module from the job cwd.
cd "${SLURM_SUBMIT_DIR:?Submit this job from the Mirage repository}"
export PYTHONPATH="$PWD/src"
export PYTHONNOUSERSITE=1 PYTHONSAFEPATH=1
if [[ "$mirage_python" != /* ]]; then
    mirage_python="$PWD/$mirage_python"
fi
if [[ ! -f "$mirage_python" || ! -x "$mirage_python" ||
      ! -f "$PWD/src/mirage/__init__.py" ||
      ! -f "$PWD/src/mirage/__main__.py" || ! -f "$PWD/src/mirage/cli.py" ||
      ! -f "$PWD/src/mirage/centaur/REVISION" ]]; then
    echo "Expected the Mirage checkout and an executable launcher Python" >&2
    exit 2
fi
if [[ ${1-} == --cli ]]; then
    shift
    case ${1-} in
        init|prepare|preflight|pilot|manifest|pilot-report|status|analyze|replay)
            "$mirage_python" -P -m mirage "$@"
            exit 0
            ;;
        *)
            echo "Expected a public preparation, reporting or replay command" >&2
            exit 2
            ;;
    esac
fi
if [[ $# != 1 || $1 != /* ]]; then
    echo "Pass one absolute frozen campaign directory or --cli COMMAND [ARGS...]" >&2
    exit 2
fi
ROOT=$1
child=""
warn_stop() {
    if [[ -n "$child" ]]; then
        kill -USR1 "$child" 2>/dev/null || true
    fi
}
trap warn_stop USR1 TERM
"$mirage_python" -P -m mirage resume "$ROOT" &
child=$!
# A trapped Slurm warning interrupts wait. Keep the allocation during drain.
while true; do
    status=0
    wait "$child" || status=$?
    if ! kill -0 "$child" 2>/dev/null; then
        exit "$status"
    fi
done
