// The single track's pair-logit projection as cf-af3 calls it (af3/src/trunk.cuh, singleTrack -> lnHeads128<16> ->
// lnHeadsRaw -> lnHeadsK), the interface a candidate kernel implements. See README.md for the math and the layouts.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>

struct LnHeadsArgs {
  // [rows][C]: the pair's rows, bf16 when pairBf16 (the trunk's pair), else f32. The buffer may hold more rows than the
  // call's; those may hold anything.
  const void* x;
  bool pairBf16;
  const float* lnScale;      // [C]
  const float* lnOffset;     // [C]
  const __half* w;           // [C][N] f16, the projection
  const float* rowBias;      // [rows], added to every head of a row, or null
  // [N][rows]: out[h][r] = (LN(x[r]) W)[h] + rowBias[r]. Nothing else may be written.
  float* out;
  size_t rows;
  int C;                     // 128
  int N;                     // 16
  hipStream_t stream;
};

// A candidate: false if it does not handle this call (nothing written), else writes out on args.stream. Asynchronous,
// like a kernel launch; the harness synchronizes. Must give the same result on every call for the same inputs.
bool lnHeadsCandidate(const LnHeadsArgs& args);
const char* lnHeadsCandidateName();
