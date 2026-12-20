// The default candidate: the baseline itself, so that --impl=candidate exercises the whole harness (checks, timing,
// RATIO near 100%). A candidate source defines the two functions of grid_in.h; build it with
// `CANDIDATE=path/to/it.cu bash build.sh`. (Included at the end of bench.cu, so runBaseline is in scope.)
#include "grid_in.h"

void gridInCandidate(const GridInArgs& a) { runBaseline(a); }
const char* gridInCandidateName() { return "stub: the baseline (gridInRaw)"; }
