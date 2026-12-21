#!/usr/bin/env bash
# Builds ./check beside this script (or in OUT): [ARCH=gfx950] [OUT=dir] bash build.sh. hipcc from PATH.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "${here}/../../.." && pwd)"
arch="${ARCH:-gfx950}"
out="${OUT:-${here}}"
command -v hipcc >/dev/null || { echo "no hipcc on PATH" >&2; exit 1; }
mkdir -p "${out}"
hipcc -x hip -O3 -std=c++17 "--offload-arch=${arch}" -fgpu-default-stream=per-thread -fgpu-flush-denormals-to-zero \
  -I"${root}/hip/shim" -include "${root}/hip/cuda_to_hip.h" "${here}/check.cu" -lhipblas -lhipblaslt -ldl \
  -o "${out}/check"
echo "built ${out}/check for ${arch}"
