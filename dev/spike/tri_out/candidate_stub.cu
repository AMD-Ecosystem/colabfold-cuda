// The candidate slot when no candidate is built: --impl=candidate refuses. A candidate source defines the two
// functions of tri_out.h; build it with `CANDIDATE=path/to/it.cu bash build.sh`.
#include "tri_out.h"
#include <cstdio>
#include <cstdlib>

void triOutCandidate(const TriOutArgs&) {
  fprintf(stderr, "no candidate built: CANDIDATE=path/to/candidate.cu bash build.sh\n");
  exit(1);
}
const char* triOutCandidateName() { return "(none built)"; }
