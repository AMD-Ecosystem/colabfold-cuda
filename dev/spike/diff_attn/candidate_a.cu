// Candidate A: af3/src/flash_mfma.cuh's token attention, the triangle attention's MFMA kernel at head width 48 with
// the query bias (mfmaa::tokenRun). Included into bench.cu, which includes flash.cuh.
#include "diff_attn.h"

void diffAttnCandidate(const DiffAttnArgs& a) {
  mfmaa::tokenRun(a.qkvg, a.bias, a.biasStride, a.qBias, a.out, a.n, a.heads, a.rows, a.scale);
}
const char* diffAttnCandidateName() { return "mfmaa::tokenRun (flash_mfma.cuh, TokenConfig)"; }
