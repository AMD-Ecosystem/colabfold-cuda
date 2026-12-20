#!/usr/bin/env bash
# Builds the AlphaFold 2 triangle multiplication output-stage harness: ./bench beside this script.
#
#   [CANDIDATE=path/to/candidate.cu] [CANDIDATE_FLAGS="-DNAME=VALUE ..."] [ARCH=gfx950] [OUT=dir] bash build.sh
#
# hipcc from PATH, with the native ports' own flags (build.sh at the repository root). OUT defaults to this directory.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "${here}/../../.." && pwd)"
arch="${ARCH:-gfx950}"
out="${OUT:-${here}}"
candidate="${CANDIDATE:-${here}/candidate_stub.cu}"
[[ -f "${candidate}" ]] || { echo "no candidate source ${candidate}" >&2; exit 1; }
command -v hipcc >/dev/null || { echo "no hipcc on PATH" >&2; exit 1; }
mkdir -p "${out}"

flags=(-x hip -O3 -std=c++17 "--offload-arch=${arch}" -fgpu-default-stream=per-thread -fgpu-flush-denormals-to-zero
  -I"${root}/hip/shim" -include "${root}/hip/cuda_to_hip.h" -I"${here}")
# (one translation unit: cf-af3's headers define non-inline kernels, so a candidate that includes them cannot be
# linked beside bench.cu)
hipcc "${flags[@]}" ${CANDIDATE_FLAGS:-} -DTRIOUT_CANDIDATE_SOURCE="\"${candidate}\"" "${here}/bench.cu" \
  -lhipblas -lhipblaslt -ldl -o "${out}/bench"
echo "built ${out}/bench (candidate: ${candidate}) for ${arch}"
