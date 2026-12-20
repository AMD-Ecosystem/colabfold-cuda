// The default candidate: the baseline's own call, so that `--impl=candidate` exercises the harness end to end. A
// candidate source defines the two functions of trimul.h; build it with `CANDIDATE=path/to/it.cu bash build.sh`. It is
// included at the end of bench.cu, after cf-af2's kernels.
#include "trimul.h"

void triInCandidate(const TriInArgs& a) {
  PAIR16 = false;
  triInRaw<__hip_bfloat16, true>(a.pair, a.mask, a.lnScale, a.lnOffset, reinterpret_cast<const half*>(a.wpg),
                                 reinterpret_cast<const half*>(a.wg), a.bias, a.a, a.b, reinterpret_cast<half*>(a.t2),
                                 a.n, a.np, a.cs);
}
const char* triInCandidateName() { return "stub: the baseline's triInRaw call"; }
