// Candidate: the native-MFMA output stage (ef2/src/trimul256_mfma.cuh). Included at the end of bench.cu.
#include "../../../ef2/src/trimul256_mfma.cuh"
#include "tri_out256.h"

void triOut256Candidate(const TriOut256Args& a) {
  if (a.stream != STREAM || a.C != mfma256::C || !mfma256::triOutRun(a.prod, a.cnScale, a.cnOffset, a.wout, a.t2, a.pair, a.n, a.np, a.cs)) {
    fprintf(stderr, "candidate_a: not on STREAM, or sizes, alignment or device outside the kernel's range\n");
    exit(1);
  }
}
const char* triOut256CandidateName() { return "mfma256 outK (candidate_a.cu)"; }
