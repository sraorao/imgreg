#!/usr/bin/env bash
# Create (or update) the `imgreg` conda environment and install the tool into it.
#
#     bash scripts/install.sh                 # runtime only
#     bash scripts/install.sh --dev           # plus pytest
#     bash scripts/install.sh --name NAME     # a different env name
#
# Uses mamba when available (much faster), otherwise conda.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="imgreg"
DEV=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dev) DEV=1; shift ;;
        --name) ENV_NAME="$2"; shift 2 ;;
        -h|--help) sed -n '2,8p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

if command -v mamba >/dev/null 2>&1; then
    CONDA=mamba
elif command -v conda >/dev/null 2>&1; then
    CONDA=conda
elif [[ -x "$HOME/mambaforge/bin/mamba" ]]; then
    CONDA="$HOME/mambaforge/bin/mamba"
else
    echo "error: neither mamba nor conda found on PATH" >&2
    exit 1
fi

if "$CONDA" env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo ">> updating existing env '$ENV_NAME'"
    "$CONDA" env update -n "$ENV_NAME" -f "$ROOT/environment.yml"
else
    echo ">> creating env '$ENV_NAME'"
    "$CONDA" env create -n "$ENV_NAME" -f "$ROOT/environment.yml"
fi

if [[ "$(uname -s)" == "Linux" ]]; then
    echo ">> applying Linux overlay (libglx-devel)"
    "$CONDA" env update -n "$ENV_NAME" -f "$ROOT/environment-linux.yml"
fi

if [[ $DEV -eq 1 ]]; then
    echo ">> applying dev overlay (pytest)"
    "$CONDA" env update -n "$ENV_NAME" -f "$ROOT/environment-dev.yml"
fi

# --no-deps: every dependency is already pinned by conda; letting pip resolve
# would install PyPI wheels (e.g. a second OpenCV or Qt) over the conda ones.
# The build backend (hatchling, pinned in pyproject.toml) is fetched into pip's
# isolated build environment and never lands in the runtime env.
echo ">> installing imgreg (editable)"
"$CONDA" run -n "$ENV_NAME" python -m pip install --no-deps -e "$ROOT"

echo
echo "Done. Start the tool with:"
echo "    conda activate $ENV_NAME"
echo "    imgreg                      # or: imgreg reference.ome.tif moving.svs ..."
