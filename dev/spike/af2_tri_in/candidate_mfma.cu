// The matrix-core triangle multiplication input stage (af3/src/trimul_mfma.cuh, its biased form) as a harness candidate.
#include "../../../af3/src/trimul_mfma.cuh"
#include "trimul.h"

void triInCandidate(const TriInArgs& a) {
  if (!mfmatri::triInRunBiased(a.pair, a.mask, a.lnScale, a.lnOffset, reinterpret_cast<const half*>(a.wpg),
                               reinterpret_cast<const half*>(a.wg), a.bias, a.a, a.b, reinterpret_cast<half*>(a.t2), a.n,
                               a.np, a.cs)) {
    fprintf(stderr, "mfmatri::triInRunBiased refused n %d np %d cs %zu\n", a.n, a.np, a.cs);
    exit(1);
  }
}
const char* triInCandidateName() { return "mfmatri::triInK<float, true> (matrix-core layouts, biases)"; }
