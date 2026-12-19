// The candidate slot when no candidate is built: --impl=candidate refuses. A candidate source defines the two
// functions of trimul.h; build it with `CANDIDATE=path/to/it.cu bash build.sh`.
#include "trimul.h"
#include <cstdio>
#include <cstdlib>

void triInCandidate(const TriInArgs&) {
  fprintf(stderr, "no candidate built: CANDIDATE=path/to/candidate.cu bash build.sh\n");
  exit(1);
}
const char* triInCandidateName() { return "(none built)"; }
