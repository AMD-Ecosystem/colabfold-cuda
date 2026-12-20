// The candidate slot when no candidate is built: --impl=candidate refuses. A candidate source defines the two
// functions of ln_heads.h; build it with `CANDIDATE=path/to/it.cu bash build.sh`.
#include "ln_heads.h"
#include <cstdio>
#include <cstdlib>

bool lnHeadsCandidate(const LnHeadsArgs&) {
  fprintf(stderr, "no candidate built: CANDIDATE=path/to/candidate.cu bash build.sh\n");
  exit(1);
}
const char* lnHeadsCandidateName() { return "(none built)"; }
