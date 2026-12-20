// Candidate: the native-MFMA input stage (ef2/src/trimul256_mfma.cuh), its LN'd rows in a scratch buffer of its own.
// Included at the end of bench.cu.
#include "../../../ef2/src/trimul256_mfma.cuh"
#include "tri_in256.h"

void triIn256Candidate(const TriIn256Args& a) {
  static half* xn = nullptr;
  static size_t have = 0;
  const size_t need = a.cs * a.C;
  if (need > have) {
    if (xn) HK(hipFree(xn));
    HK(hipMalloc(&xn, need * sizeof(half)));
    have = need;
  }
  if (a.stream != STREAM || a.C != mfma256::C || !mfma256::triInRun(a.pair, a.mask, a.lnScale, a.lnOffset, a.wpg, a.wg, a.a, a.b, a.t2, xn, a.n,
                                              a.np, a.cs)) {
    fprintf(stderr, "candidate_a: not on STREAM, or sizes, alignment or device outside the kernel's range\n");
    exit(1);
  }
}
const char* triIn256CandidateName() { return "mfma256 lnK + projK (candidate_a.cu)"; }
