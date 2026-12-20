// The default candidate: the baseline itself, so that --impl=candidate exercises the whole harness (checks, timing,
// RATIO near 100%). A candidate source defines the two functions of grid_out.h; build it with
// `CANDIDATE=path/to/it.cu bash build.sh`. (Included at the end of bench.cu, so runBaseline is in scope.)
#include "grid_out.h"

void gridOutCandidate(const GridOutArgs& a) { runBaseline(a); }
const char* gridOutCandidateName() { return "stub: the baseline (gridOutRaw)"; }
