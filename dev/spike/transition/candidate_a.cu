// The matrix-core pair transition (af3/src/transition_mfma.cuh) as a harness candidate.
#include "../../../af3/src/flash.cuh"
#include "../../../af3/src/transition_mfma.cuh"
#include "transition.h"

void transitionCandidate(const TransitionArgs& a) {
  if (!mfmat::transitionRun(a.x, a.rows, a.C, a.I, a.lnScale, a.lnOffset, reinterpret_cast<const half*>(a.w1),
                            reinterpret_cast<const half*>(a.w2), a.pairBf16)) {
    fprintf(stderr, "mfmat::transitionRun refused rows %zu C %d I %d\n", a.rows, a.C, a.I);
    exit(1);
  }
}
const char* transitionCandidateName() { return "mfmat::transitionK (matrix-core layouts)"; }
