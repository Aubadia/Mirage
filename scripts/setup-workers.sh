#!/usr/bin/env bash
# Prepare the two independent Centaur stacks on Linux. No API or CUDA work here.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/setup-workers.sh [--resolve-only] CENTAUR_CHECKOUT NEW_DIRECTORY

Create pinned, hashed dependency files and fresh Python 3.12 (PyTorch 2.7.1)
and Python 3.14 (PyTorch 2.15.0) environments. Run on a Linux x86_64 host.
--resolve-only writes dependency files without installing any worker packages.
Set MIRAGE_BACKEND_27 and MIRAGE_BACKEND_215 to site-approved uv torch backends
when using another CUDA wheel feed. Both default to the configured package index.
EOF
}
if [[ ${1:-} == "--help" || ${1:-} == "-h" ]]; then
    usage
    exit 0
fi
resolve=0
if [[ ${1:-} == "--resolve-only" ]]; then
    resolve=1
    shift
fi
if [[ $# != 2 ]]; then
    usage >&2
    exit 2
fi
centaur=$(cd "$1" && pwd -P)
destination=$2
# Slurm executes a spooled copy, so use the submit directory in a batch job.
repo=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd -P)}
pin=$(<"$repo/src/mirage/centaur/REVISION")
if [[ $(git -C "$centaur" rev-parse HEAD) != "$pin" ||
      -n $(git -C "$centaur" status --porcelain --untracked-files=no) ]]; then
    echo "Expected an unmodified Centaur checkout at $pin" >&2
    exit 1
fi
if (( ! resolve )) && [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "Install workers on the Linux x86_64 cluster." >&2
    exit 1
fi
command -v uv >/dev/null
mkdir -p "$(dirname "$destination")"
mkdir "$destination"
destination=$(cd "$destination" && pwd -P)
cp "$centaur/requirements.txt" "$destination/2.7.1.in"
# The 2.15.0 worker uses Mirage's runtime pins plus Centaur's extra imports.
cat > "$destination/2.15.0.in" <<'EOF'
psutil==7.2.2
tensorflow==2.22.0
EOF
uv --version > "$destination/uv-version.txt"
for build in 2.7.1 2.15.0; do
    inputs=("$destination/$build.in")
    if [[ $build == 2.7.1 ]]; then
        python=3.12
        backend=${MIRAGE_BACKEND_27:-}
    else
        python=3.14
        inputs+=("$repo/pyproject.toml")
        backend=${MIRAGE_BACKEND_215:-}
    fi
    flags=()
    if [[ -n "$backend" ]]; then
        flags+=(--torch-backend "$backend")
    fi
    lock="$destination/$build.txt"
    uv pip compile --quiet --generate-hashes --python-version "$python" \
        --python-platform x86_64-unknown-linux-gnu "${flags[@]}" \
        "${inputs[@]}" --output-file "$lock"
    if (( ! resolve )); then
        venv="$destination/$build"
        # A shared home can put a different architecture's Python first on
        # PATH. Use the runnable interpreter found for this stack explicitly.
        if interpreter=$(uv python find --no-project "$python"); then
            uv venv --no-project --python "$interpreter" "$venv"
        else
            echo "No local Python $python found. Requesting a managed interpreter." >&2
            uv venv --no-project --managed-python --python "$python" "$venv"
        fi
        uv pip sync --python "$venv/bin/python" --require-hashes "${flags[@]}" "$lock"
        uv pip check --python "$venv/bin/python"
        cp "$lock" "$venv/mirage-requirements.txt"
        printf 'Worker %s ready for preflight at %s\n' "$build" "$venv/bin/python"
    fi
done
echo "Locks written under $destination. No jobs submitted."
