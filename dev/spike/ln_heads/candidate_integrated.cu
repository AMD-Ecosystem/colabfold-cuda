// The harness's candidate as integrated into cf-af3: mfmat::lnHeadsRun (af3/src/lnheads_mfma.cuh), which lnHeads128
// takes on gfx950. Builds only in a tree that has it: CANDIDATE=$PWD/dev/spike/ln_heads/candidate_integrated.cu.
#include "ln_heads.h"

bool lnHeadsCandidate(const LnHeadsArgs& a) {
  if (a.C != 128 || a.N != 16) return false;
  return mfmat::lnHeadsRun<16, 128>(reinterpret_cast<const float*>(a.x), a.lnScale, a.lnOffset,
                                    reinterpret_cast<const half*>(a.w), a.out, a.rows, a.rowBias, a.pairBf16);
}
const char* lnHeadsCandidateName() { return "mfmat::lnHeadsRun (lnheads_mfma.cuh)"; }
