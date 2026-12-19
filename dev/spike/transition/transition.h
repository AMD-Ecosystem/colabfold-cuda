// The pair transition as cf-af3's pair stack calls it (af3/src/pairtrack.cuh, transition -> fusedTransition), the
// interface a candidate kernel implements. See README.md for the math and the layouts.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>

struct TransitionArgs {
  // [rows][C], updated in place: x += SwiGLU(LayerNorm(x) W1) W2. bf16 when pairBf16 (the trunk's pair), else f32
  // (the confidence head's pairformer)
  float* x;
  bool pairBf16;
  size_t rows;
  int C;                     // 128
  int I;                     // 512: the intermediate width, W1 is C x 2I
  const float* lnScale;      // [C]
  const float* lnOffset;     // [C]
  // [C][2I] f16: columns 0..I-1 are the SwiGLU's gated half a, columns I..2I-1 its linear half b; out = silu(a) * b
  const __half* w1;
  const __half* w2;          // [I][C] f16
  hipStream_t stream;
};

// A candidate: updates x on args.stream. Asynchronous, like a kernel launch; the harness synchronizes. Must not write
// outside x's rows, and must give the same result on every call for the same inputs (it may cache data derived from
// the weights, keyed by their contents' identity as the caller passes them, as cf-af3 caches its tiled W1).
void transitionCandidate(const TransitionArgs& args);
const char* transitionCandidateName();
