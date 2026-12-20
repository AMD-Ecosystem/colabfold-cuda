// The default candidate: the baseline's own launch, so that --impl=candidate checks and times the harness against
// itself. A candidate source defines the two functions of tri_out.h; build it with
// `CANDIDATE=path/to/it.cu bash build.sh`. It is compiled into bench.cu's translation unit, after cf-af3's kernels.
#include "tri_out.h"

void triOutCandidate(const TriOutArgs& a) {
  triOutRaw<__hip_bfloat16, true>(a.prod, a.cnScale, a.cnOffset, reinterpret_cast<const half*>(a.wout), a.ob,
                                  reinterpret_cast<const half*>(a.t2), a.pair, a.n, a.np, a.cs);
}
const char* triOutCandidateName() { return "stub: the baseline's triOutRaw<bf16, bias>"; }
