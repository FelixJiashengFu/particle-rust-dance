#!/usr/bin/env bash
# Run explicitly in Ubuntu after reviewing the build and selecting a CUDA toolkit.
# No package-manager changes outside the selected build/runtime directories.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
mode="${1:-mixed}"
case "$mode" in mixed|double|single) ;; *) echo 'Expected mixed, double or single' >&2; exit 2;; esac
work="${PD_BUILD_DIR:-$HOME/.cache/particle-dance/lammps-20260930}"
dest="${PD_RUNTIME_DIR:-$HOME/.local/share/particle-dance/lammps-kk-20260930}"
worker="$here/worker.py"
if ! test -s "$worker"; then worker="$here/../../crates/hive-app/src/studio/engines/worker.py"; fi
test -s "$worker"
export CUDA_HOME="${CUDA_HOME:-$HOME/cuda-env}"
test -x "$CUDA_HOME/bin/nvcc" || { echo 'Set CUDA_HOME to the root of the selected CUDA toolkit.' >&2; exit 2; }
echo "Building LAMMPS in $work with $CUDA_HOME, installing into $dest"
mkdir -p "$work" "$dest"
cd "$work"
if ! test -e lammps; then
    git clone --depth 1 --filter=blob:none --sparse --branch stable_30Sep2026_update2 \
        https://github.com/lammps/lammps.git lammps
    git -C lammps sparse-checkout set cmake src lib/kokkos lib/fmt lib/colvars lib/h5md python
fi
test "$(git -C lammps rev-parse HEAD)" = "22e282cb80458039bbbab247e624564556e347b7"
git -C lammps diff --quiet HEAD --
if ! test -e "$dest/env"; then "${PYTHON:-python3.12}" -m venv "$dest/env"; fi
test -s "$dest/env/pyvenv.cfg"
"$dest/env/bin/python" -I -m pip install --only-binary=:all: "numpy==2.5.5"
JOBS="${JOBS:-2}" bash "$here/build_lammps.sh" "$mode"
bash "$here/stage_runtime.sh" "$work" "$dest" "$mode" "$worker"
