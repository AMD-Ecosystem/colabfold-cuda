// The candidate slot when no candidate is built: the baseline itself, so that the harness builds and every check passes
// trivially. A candidate source defines the two functions of tri_out256.h; build it with
// `CANDIDATE=path/to/it.cu bash build.sh`. (Included at the end of bench.cu, so runBaseline is in scope.)
#include "tri_out256.h"

void triOut256Candidate(const TriOut256Args& a) { runBaseline(a); }
const char* triOut256CandidateName() { return "the baseline (candidate_stub.cu)"; }
