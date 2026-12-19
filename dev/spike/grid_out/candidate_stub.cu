// The candidate slot when no candidate is built: --impl=candidate refuses. A candidate source defines the two
// functions of grid_out.h; build it with `CANDIDATE=path/to/it.cu bash build.sh`.
#include "grid_out.h"
#include <cstdio>
#include <cstdlib>

void gridOutCandidate(const GridOutArgs&) {
  fprintf(stderr, "no candidate built: CANDIDATE=path/to/candidate.cu bash build.sh\n");
  exit(1);
}
const char* gridOutCandidateName() { return "(none built)"; }
