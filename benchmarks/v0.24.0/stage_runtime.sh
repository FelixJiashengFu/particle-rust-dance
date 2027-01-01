#!/usr/bin/env bash
# Copy a completed, checked Kokkos build into a private runtime. The toolkit is
# used from $HOME/cuda-env and the official source lives in $build/lammps.
set -euo pipefail
build="$1"; runtime="$2"; mode="$3"; worker="$4"
case "$mode" in mixed|double|single) ;; *) exit 2;; esac
src="$build/lammps"
out="$build/build-$mode"
here="$(cd "$(dirname "$0")" && pwd)"
test -x "$runtime/env/bin/python"
test -s "$out/liblammps.so"
test -f "$src/src/KOKKOS/pair_lj_smooth_linear_kokkos.cpp"
mkdir -p "$runtime/module" "$runtime/$mode"
tool="${CUDA_HOME:-$HOME/cuda-env}"
test -x "$tool/bin/nvcc"
if test -e "$runtime/$mode/cuda-root.txt"; then
    test "$(cat "$runtime/$mode/cuda-root.txt")" = "$tool"
else
    printf '%s\n' "$tool" > "$runtime/$mode/cuda-root.txt"
fi
copy_checked(){
    if test -e "$2"; then cmp "$1" "$2"; else cp -L "$1" "$2"; fi
}
copy_checked "$out/liblammps.so" "$runtime/$mode/liblammps.so"
copy_checked "$out/lmp" "$runtime/$mode/lmp"
if ! test -e "$runtime/$mode/liblammps.so.0"; then
    ln -s liblammps.so "$runtime/$mode/liblammps.so.0"
fi
while read -r lib; do copy_checked "$lib" "$runtime/$mode/$(basename "$lib")"; done < <(find "$out" -name 'libkokkos*.so*')
if ! test -d "$runtime/module/lammps"; then
    cp -R "$src/python/lammps" "$runtime/module/"
fi
copy_checked "$here/run-kk.sh" "$runtime/run-kk.sh"
copy_checked "$here/bridge.py" "$runtime/bridge.py"
copy_checked "$worker" "$runtime/worker.py"
copy_checked "$src/LICENSE" "$runtime/LICENSE.lammps"
cd "$runtime"
export LD_LIBRARY_PATH="$PWD/$mode:$tool/lib:$tool/lib64:$tool/targets/x86_64-linux/lib:/usr/lib/wsl/lib"
ldd "$mode/liblammps.so"
sha256sum "$mode/liblammps.so" worker.py
"$mode/lmp" -h | grep -E 'LAMMPS|Large-scale|lj/smooth/linear/kk|nve/kk|CUDA|KOKKOS|precision' |head -n 22
