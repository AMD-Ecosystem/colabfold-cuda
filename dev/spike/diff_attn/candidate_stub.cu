// The candidate slot when no candidate is built: --impl=candidate refuses. A candidate source defines the two
// functions of diff_attn.h; build it with `CANDIDATE=path/to/it.cu bash build.sh`.
#include "diff_attn.h"
#include <cstdio>
#include <cstdlib>

void diffAttnCandidate(const DiffAttnArgs&) {
  fprintf(stderr, "no candidate built: CANDIDATE=path/to/candidate.cu bash build.sh\n");
  exit(1);
}
const char* diffAttnCandidateName() { return "(none built)"; }
