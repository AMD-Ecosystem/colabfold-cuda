// The matrix-core AF2 pair transition (af3/src/transition_mfma.cuh, transitionReluRun) as a harness candidate.
// Test-build switches: -DRELU_WAVES=W -DRELU_ROW_BLOCKS=R (the workgroup shape, default the header's), -DRELU_CHAIN
// (Y^T accumulated through the MFMAs' C across chunks instead of from zero each chunk).
#include "../../../af3/src/flash.cuh"
#include "../../../af3/src/transition_mfma.cuh"
#include "transition.h"

#if defined(RELU_WAVES) && defined(RELU_ROW_BLOCKS)
using CandidateConfig = mfmat::ReluConfig<RELU_WAVES, RELU_ROW_BLOCKS>;
#else
using CandidateConfig = mfmat::ReluTransitionConfig;
#endif
#ifdef RELU_CHAIN
constexpr bool CANDIDATE_FROM_ZERO = false;
#else
constexpr bool CANDIDATE_FROM_ZERO = true;
#endif

void transitionCandidate(const TransitionArgs& a) {
  if (!mfmat::transitionReluRun<CandidateConfig, CANDIDATE_FROM_ZERO>(
        a.x, a.rows, a.C, a.I, a.lnScale, a.lnOffset, reinterpret_cast<const half*>(a.w1),
        reinterpret_cast<const half*>(a.w2), a.b1, a.b2, a.pairBf16)) {
    fprintf(stderr, "mfmat::transitionReluRun refused rows %zu C %d I %d\n", a.rows, a.C, a.I);
    exit(1);
  }
}
const char* transitionCandidateName() {
  static char name[128];
  snprintf(name, sizeof(name), "mfmat::transitionReluK (%d x %d, Y^T %s)", CandidateConfig::WAVES,
           CandidateConfig::ROW_BLOCKS, CANDIDATE_FROM_ZERO ? "from zero each chunk" : "through C");
  return name;
}
