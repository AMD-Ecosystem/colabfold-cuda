// The matrix-core widening (af3/src/transition256_mfma.cuh) as a harness candidate.
#include "../../../af3/src/flash.cuh"
#include "../../../af3/src/transition256_mfma.cuh"
#include "transition256.h"

void transUpCandidate(const TransUpArgs& a) {
  if (!mfmatu::transitionUpRun(a.x, a.pairBf16, a.rows, a.C, a.I, a.lnScale, a.lnOffset, reinterpret_cast<const half*>(a.w1),
                               reinterpret_cast<half*>(a.gated))) {
    fprintf(stderr, "mfmatu::transitionUpRun refused rows %zu C %d I %d\n", a.rows, a.C, a.I);
    exit(1);
  }
}
const char* transUpCandidateName() { return "mfmatu::transitionUpK (matrix-core layouts)"; }
