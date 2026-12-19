// The candidate slot when no candidate is built: --impl=candidate refuses. A candidate source defines the two
// functions of grid_in.h; build it with `CANDIDATE=path/to/it.cu bash build.sh`.
#include "grid_in.h"
#include <cstdio>
#include <cstdlib>

void gridInCandidate(const GridInArgs&) {
  fprintf(stderr, "no candidate built: CANDIDATE=path/to/candidate.cu bash build.sh\n");
  exit(1);
}
const char* gridInCandidateName() { return "(none built)"; }
