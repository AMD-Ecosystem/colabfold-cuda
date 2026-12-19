// Candidate A: af3/src/flash_mfma.cuh's grid attention kernel at head width 16 (mfmaa::templateRun). Included into
// bench.cu, which includes flash.cuh.
#include "tmpl_attn.h"

void tmplAttnCandidate(const TmplAttnArgs& a) {
  mfmaa::templateRun(a.qkvg, a.bias, a.biasStride, a.out, a.n, a.heads, a.rows, a.scale);
}
const char* tmplAttnCandidateName() { return "mfmaa::templateRun (flash_mfma.cuh, TemplateConfig)"; }
