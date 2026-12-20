// The pair transition as cf-af2's Evoformer calls it (af2/src/evoformer.cuh, transition at 128 channels ->
// fusedTransitionRaw<true>), the interface a candidate kernel implements. See README.md for the math and the layouts.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>

struct TransitionArgs {
  // [rows][C], updated in place: x += ReLU(LayerNorm(x) W1 + b1) W2 + b2. bf16 when pairBf16, else f32 (cf-af2's pair
  // on AMD GPUs)
  float* x;
  bool pairBf16;
  size_t rows;
  int C;                     // 128
  int I;                     // 512: the intermediate width, W1 is C x I
  const float* lnScale;      // [C]
  const float* lnOffset;     // [C]
  const __half* w1;          // [C][I] f16
  const __half* w2;          // [I][C] f16
  const float* b1;           // [I]
  const float* b2;           // [C]
  hipStream_t stream;
};

// A candidate: updates x on args.stream. Asynchronous, like a kernel launch; the harness synchronizes. Must not write
// outside x's rows, and must give the same result on every call for the same inputs (it may cache data derived from
// the weights, keyed by their contents' identity as the caller passes them, as cf-af2 caches its tiled W1).
void transitionCandidate(const TransitionArgs& args);
const char* transitionCandidateName();
