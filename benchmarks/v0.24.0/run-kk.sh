#!/usr/bin/env bash
# Single-rank LAMMPS. No inherited DLL directory, CUDA platform or WSL Python.
set -euo pipefail
cd "$(dirname "$0")"
mode="$1"
shift
case "$mode" in
    mixed|double|single) lib="$mode"; export PARTICLE_DANCE_KOKKOS_CUDA="$mode" ;;
    cpu) lib=mixed; unset PARTICLE_DANCE_KOKKOS_CUDA ;;
    *) echo "Unknown Kokkos mode" >&2; exit 2 ;;
esac
test -x env/bin/python
test -f "$lib/liblammps.so"
export PATH="/usr/lib/wsl/lib:/usr/local/bin:/usr/bin:/bin"
if test -s "$lib/cuda-root.txt"; then
    IFS= read -r tool < "$lib/cuda-root.txt"
else
    tool="${CUDA_HOME:-$HOME/cuda-env}"
fi
export LD_LIBRARY_PATH="$PWD/$lib:$tool/lib:$tool/lib64:$tool/targets/x86_64-linux/lib:/usr/lib/wsl/lib"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export KOKKOS_DISABLE_WARNINGS=1
exec "$PWD/env/bin/python" -B -I -u "$PWD/bridge.py" "$@"
