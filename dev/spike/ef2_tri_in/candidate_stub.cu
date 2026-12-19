// The candidate slot when no candidate is built: the baseline itself, so that the harness builds and every check passes
// trivially. A candidate source defines the two functions of tri_in256.h; build it with
// `CANDIDATE=path/to/it.cu bash build.sh`. (Included at the end of bench.cu, so runBaseline is in scope.)
#include "tri_in256.h"

void triIn256Candidate(const TriIn256Args& a) { runBaseline(a); }
const char* triIn256CandidateName() { return "the baseline (candidate_stub.cu)"; }
