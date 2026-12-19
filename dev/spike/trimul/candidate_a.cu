// The matrix-core triangle multiplication input stage (af3/src/trimul_mfma.cuh) as a harness candidate.
#include "../../../af3/src/flash.cuh"
#include "../../../af3/src/trimul_mfma.cuh"
#include "trimul.h"

void triInCandidate(const TriInArgs& a) {
  if (!mfmatri::triInRun(a.pair, a.pairBf16, a.mask, a.lnScale, a.lnOffset, reinterpret_cast<const half*>(a.wpg),
                         reinterpret_cast<const half*>(a.wg), a.a, a.b, reinterpret_cast<half*>(a.t2), a.n, a.np, a.cs)) {
    fprintf(stderr, "mfmatri::triInRun refused n %d np %d cs %zu\n", a.n, a.np, a.cs);
    exit(1);
  }
}
const char* triInCandidateName() { return "mfmatri::triInK (matrix-core layouts, weights in registers)"; }
