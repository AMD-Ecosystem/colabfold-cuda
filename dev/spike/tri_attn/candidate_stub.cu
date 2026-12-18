// The candidate slot when no candidate is built: --impl=candidate refuses. A candidate source defines the two
// functions of tri_attn.h; build it with `CANDIDATE=path/to/it.cu bash build.sh`.
#include "tri_attn.h"
#include <cstdio>
#include <cstdlib>

void triAttnCandidate(const TriAttnArgs&) {
  fprintf(stderr, "no candidate built: CANDIDATE=path/to/candidate.cu bash build.sh\n");
  exit(1);
}
const char* triAttnCandidateName() { return "(none built)"; }
