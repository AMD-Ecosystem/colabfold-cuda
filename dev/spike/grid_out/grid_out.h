// The triangle attention's output projection at 128 channels as cf-af3's pair stack calls it (af3/src/pairtrack.cuh,
// gridAttention -> gridOut128 -> gridOutRaw on HIP), the interface a candidate kernel implements. See README.md for the
// math and the layouts.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>

struct GridOutArgs {
  // [rows][C] f16: the attention's gated output for the call's rows, row q in the attention's (row, position) order
  // Q = q0 + q = r * n + s. The buffer may hold more rows than the call's; those may hold anything.
  const __half* gathered;
  const __half* wout;        // [C][C] f16, the output projection
  const float* ob;           // [C], its bias, or null
  // [n * n][C], updated in place: pair (r, s) += gathered[q] Wout + ob - pair (s, r) when tr (the column direction).
  // bf16 when pairBf16 (the trunk's pair), else f32. Nothing else may be written.
  float* pair;
  bool pairBf16;
  int n;
  size_t q0, rows;
  bool tr;
  int C;                     // 128
  hipStream_t stream;
};

// A candidate: updates pair on args.stream. Asynchronous, like a kernel launch; the harness synchronizes. Must give the
// same result on every call for the same inputs (it may cache data derived from the weights, keyed by their address).
void gridOutCandidate(const GridOutArgs& args);
const char* gridOutCandidateName();
