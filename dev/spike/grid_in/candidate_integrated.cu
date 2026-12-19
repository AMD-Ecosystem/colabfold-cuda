// The matrix-core grid attention input projection as cf-af3 integrates it (af3/src/trimul_mfma.cuh on the port branch,
// gridInRun taking the mask and the gate bias as its C floats) as a harness candidate. Build it in that tree:
// CANDIDATE=$PWD/dev/spike/grid_in/candidate_integrated.cu bash dev/spike/grid_in/build.sh
#include "../../../af3/src/flash.cuh"
#include "../../../af3/src/trimul_mfma.cuh"
#include "grid_in.h"

void gridInCandidate(const GridInArgs& a) {
  if (!mfmatri::gridInRun(a.pair, a.pairBf16, nullptr, a.lnScale, a.lnOffset, reinterpret_cast<const half*>(a.wq), a.qb,
                          reinterpret_cast<half*>(a.out), a.n, a.q0, a.rows, a.tr, reinterpret_cast<const half*>(a.wb),
                          reinterpret_cast<half*>(a.bias), a.heads, a.stride, a.swap, a.wlo, a.whi)) {
    fprintf(stderr, "mfmatri::gridInRun refused n %d q0 %zu rows %zu\n", a.n, a.q0, a.rows);
    exit(1);
  }
}
const char* gridInCandidateName() { return "mfmatri::gridInK (matrix-core layouts, weights in registers)"; }
