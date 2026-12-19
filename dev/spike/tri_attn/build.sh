#!/usr/bin/env bash
# Builds the triangle attention harness: ./bench (and ./shim_probe) beside this script.
#
#   [CANDIDATE=path/to/candidate.cu] [ARCH=gfx950] [OUT=dir] bash build.sh
#
# hipcc from PATH, with cf-af3's own flags (build.sh at the repository root). OUT defaults to this directory.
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
hipcc "${flags[@]}" -c "${here}/bench.cu" -o "${out}/bench.o"
hipcc "${flags[@]}" -c "${candidate}" -o "${out}/candidate.o"
hipcc "--offload-arch=${arch}" "${out}/bench.o" "${out}/candidate.o" -lhipblas -lhipblaslt -ldl -o "${out}/bench"
hipcc "${flags[@]}" -c "${here}/padtest.cu" -o "${out}/padtest.o"
hipcc "--offload-arch=${arch}" "${out}/padtest.o" "${out}/candidate.o" -o "${out}/padtest"
hipcc "${flags[@]}" "${here}/shim_probe.cu" -lhipblas -lhipblaslt -ldl -o "${out}/shim_probe"
hipcc "${flags[@]}" -fPIC -shared "${here}/pylib.cu" -lhipblas -lhipblaslt -ldl -o "${out}/libtriattn.so"
for level in 1 2; do
  hipcc "${flags[@]}" -DTRI_SPIKE_ABLATE="${level}" "${here}/ablate.cu" -lhipblas -lhipblaslt -ldl -o "${out}/ablate${level}"
done
rm -f "${out}/bench.o" "${out}/padtest.o" "${out}/candidate.o"
echo "built ${out}/bench and padtest (candidate: ${candidate}), shim_probe, ablate1, ablate2 and libtriattn.so for ${arch}"
