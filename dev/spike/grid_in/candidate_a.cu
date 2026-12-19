// The matrix-core grid attention input projection (af3/src/trimul_mfma.cuh, gridInK) as a harness candidate.
#include "../../../af3/src/flash.cuh"
#include "../../../af3/src/trimul_mfma.cuh"
#include "grid_in.h"

void gridInCandidate(const GridInArgs& a) {
  if (!mfmatri::gridInRun(a.pair, a.pairBf16, a.lnScale, a.lnOffset, reinterpret_cast<const half*>(a.wq),
                          a.qb ? a.qb - 3 * a.C : nullptr, reinterpret_cast<half*>(a.out), a.n, a.q0, a.rows, a.tr,
                          reinterpret_cast<const half*>(a.wb), reinterpret_cast<half*>(a.bias), a.heads, a.stride, a.swap,
                          a.wlo, a.whi)) {
    fprintf(stderr, "mfmatri::gridInRun refused n %d q0 %zu rows %zu\n", a.n, a.q0, a.rows);
    exit(1);
  }
}
const char* gridInCandidateName() { return "mfmatri::gridInK (matrix-core layouts, weights in registers)"; }
