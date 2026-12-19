// The candidate slot when no candidate is built: --impl=candidate refuses. A candidate source defines the two
// functions of tmpl_attn.h; build it with `CANDIDATE=path/to/it.cu bash build.sh`.
#include "tmpl_attn.h"
#include <cstdio>
#include <cstdlib>

void tmplAttnCandidate(const TmplAttnArgs&) {
  fprintf(stderr, "no candidate built: CANDIDATE=path/to/candidate.cu bash build.sh\n");
  exit(1);
}
const char* tmplAttnCandidateName() { return "(none built)"; }
