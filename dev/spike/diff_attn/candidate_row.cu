// Candidate: af3/src/flash_mfma.cuh's one-row token attention (mfmaa::tokenRowRun, TokenRowConfig), as cf-ef2's sampler
// calls it; several rows run one call each. Included into bench.cu, which includes flash.cuh.
#include "diff_attn.h"

void diffAttnCandidate(const DiffAttnArgs& a) {
  const size_t W = (size_t)a.heads * DIFF_HEAD_DIM;
  for (size_t r = 0; r < a.rows; ++r)
    mfmaa::tokenRowRun(a.qkvg + r * a.n * 4 * W, a.bias, a.biasStride, a.qBias, a.out + r * a.n * W, a.n, a.heads, a.scale);
}
const char* diffAttnCandidateName() { return "mfmaa::tokenRowRun (flash_mfma.cuh, TokenRowConfig), a call a row"; }
