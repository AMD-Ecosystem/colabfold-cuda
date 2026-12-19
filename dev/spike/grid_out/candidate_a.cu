// The matrix-core grid attention output projection (af3/src/trimul_mfma.cuh, gridOutK) as a harness candidate.
#include "../../../af3/src/flash.cuh"
#include "../../../af3/src/trimul_mfma.cuh"
#include "grid_out.h"

void gridOutCandidate(const GridOutArgs& a) {
  if (!mfmatri::gridOutRun(reinterpret_cast<const half*>(a.gathered), reinterpret_cast<const half*>(a.wout), a.ob, a.pair,
                           a.pairBf16, a.n, a.q0, a.rows, a.tr)) {
    fprintf(stderr, "mfmatri::gridOutRun refused n %d q0 %zu rows %zu\n", a.n, a.q0, a.rows);
    exit(1);
  }
}
const char* gridOutCandidateName() { return "mfmatri::gridOutK (matrix-core layouts, weights in registers)"; }
