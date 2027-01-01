#!/usr/bin/env bash
# Run from the working directory containing a clean checkout named lammps.
set -euo pipefail
root="$PWD"
prec="${1:-mixed}"
case "$prec" in mixed|double|single) ;; *) exit 2;; esac
tool="${CUDA_HOME:-$HOME/cuda-env}"
src="$root/lammps"
out="$root/build-$prec"
test -x "$tool/bin/nvcc"
test -f "$src/src/KOKKOS/pair_lj_smooth_linear_kokkos.cpp"
export PATH="$tool/bin:/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
export LD_LIBRARY_PATH="$tool/lib:$tool/lib64:$tool/targets/x86_64-linux/lib:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDACXX="$tool/bin/nvcc"
export NVCC_WRAPPER_DEFAULT_COMPILER="${NVCC_WRAPPER_DEFAULT_COMPILER:-$(command -v g++)}"
export CUDAHOSTCXX="$NVCC_WRAPPER_DEFAULT_COMPILER"
export CUDAToolkit_ROOT="$tool"
export CUDA_HOME="$tool"
export CUDA_PATH="$tool"
export CC="${CC:-$(command -v gcc)}"
export CXX="$src/lib/kokkos/bin/nvcc_wrapper"
export CPLUS_INCLUDE_PATH="$tool/targets/x86_64-linux/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
cmake -S "$src/cmake" -B "$out" -C "$src/cmake/presets/kokkos-cuda.cmake" \
 -DCMAKE_CXX_STANDARD=20 "-DKokkos_ARCH_${PD_ARCH:-TURING75}=ON" -DKokkos_ENABLE_CUDA_LAMBDA=ON \
 -DPKG_KOKKOS=ON -DPKG_EXTRA-PAIR=ON -DKOKKOS_PREC="$prec" \
 -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DBUILD_MPI=OFF -DBUILD_OMP=OFF \
 -DCMAKE_DISABLE_FIND_PACKAGE_MPI=ON -DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON \
 -DWITH_GZIP=OFF -DWITH_PNG=OFF -DWITH_JPEG=OFF -DWITH_FFMPEG=OFF -DWITH_CURL=OFF \
 -DCMAKE_PREFIX_PATH="$tool" -DCMAKE_BUILD_RPATH="$tool/lib;$tool/targets/x86_64-linux/lib;/usr/lib/wsl/lib"
cmake --build "$out" --parallel "${JOBS:-3}" --target lmp
"$out/lmp" -h > "$out/installed-styles.txt"
grep -E 'KOKKOS|SM_75|lj/smooth/linear/kk|nve/kk|CUDA|precision' "$out/installed-styles.txt" | head -n 30
sha256sum "$out"/lmp "$out"/liblammps.so
