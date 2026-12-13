#!/usr/bin/env bash
# Run in the MACE environment; SOURCE must be a dedicated ACEsuit/lammps checkout.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${LAMMPS_SOURCE:?Set LAMMPS_SOURCE to a dedicated ACEsuit/lammps source tree}"
test -f "$LAMMPS_SOURCE/src/ML-MACE/pair_mace.cpp"
for name in fix_nequip_electrostatic.cpp fix_nequip_electrostatic.h; do
  if [[ -e "$LAMMPS_SOURCE/src/$name" ]] && ! cmp -s "$HERE/src/$name" "$LAMMPS_SOURCE/src/$name"; then
    echo "Refusing to overwrite a different $name; use a fresh source checkout." >&2
    exit 1
  fi
  cp "$HERE/src/$name" "$LAMMPS_SOURCE/src/$name"
done
TORCH_PREFIX="$("${PYTHON:-python}" -c 'import torch; print(torch.utils.cmake_prefix_path)')"
BUILD="${BUILD_DIR:-$LAMMPS_SOURCE/build-au-water}"
cmake -S "$LAMMPS_SOURCE/cmake" -B "$BUILD" \
  -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_STANDARD=17 \
  -D CMAKE_CXX_STANDARD_REQUIRED=ON -D PKG_ML-MACE=ON \
  -D BUILD_MPI=OFF -D CMAKE_PREFIX_PATH="$TORCH_PREFIX" ${EXTRA_CMAKE_ARGS:-}
cmake --build "$BUILD" --parallel "${BUILD_JOBS:-2}"
"$BUILD/lmp" -h
