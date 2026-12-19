// The candidate slot when no candidate is built: --impl=candidate refuses. A candidate source defines the two
// functions of transition256.h; build it with `CANDIDATE=path/to/it.cu bash build.sh`.
#include "transition256.h"
#include <cstdio>
#include <cstdlib>

void transUpCandidate(const TransUpArgs&) {
  fprintf(stderr, "no candidate built: CANDIDATE=path/to/candidate.cu bash build.sh\n");
  exit(1);
}
const char* transUpCandidateName() { return "(none built)"; }
