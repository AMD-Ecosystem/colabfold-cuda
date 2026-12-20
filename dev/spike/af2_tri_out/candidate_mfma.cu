// The matrix-core triangle multiplication output stage (af3/src/trimul_mfma.cuh, its biased form) as a harness candidate.
#include "../../../af3/src/trimul_mfma.cuh"
#include "tri_out.h"

void triOutCandidate(const TriOutArgs& a) {
  if (!mfmatri::triOutRunBiased(a.prod, a.cnScale, a.cnOffset, reinterpret_cast<const half*>(a.wout), a.ob,
                                reinterpret_cast<const half*>(a.t2), a.pair, a.n, a.np, a.cs)) {
    fprintf(stderr, "mfmatri::triOutRunBiased refused n %d np %d cs %zu\n", a.n, a.np, a.cs);
    exit(1);
  }
}
const char* triOutCandidateName() { return "mfmatri::triOutK<float, true> (matrix-core layouts, output bias)"; }
