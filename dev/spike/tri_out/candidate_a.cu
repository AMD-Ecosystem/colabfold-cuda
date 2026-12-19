// The matrix-core triangle multiplication output stage (af3/src/trimul_mfma.cuh, triOutK) as a harness candidate.
#include "../../../af3/src/flash.cuh"
#include "../../../af3/src/trimul_mfma.cuh"
#include "tri_out.h"

void triOutCandidate(const TriOutArgs& a) {
  if (!mfmatri::triOutRun(a.prod, a.cnScale, a.cnOffset, reinterpret_cast<const half*>(a.wout),
                          reinterpret_cast<const half*>(a.t2), a.pair, a.pairBf16, a.n, a.np, a.cs)) {
    fprintf(stderr, "mfmatri::triOutRun refused n %d np %d cs %zu\n", a.n, a.np, a.cs);
    exit(1);
  }
}
const char* triOutCandidateName() { return "mfmatri::triOutK (matrix-core layouts, weights in registers)"; }
