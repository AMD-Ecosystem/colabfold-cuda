// The triangle multiplication's output stage as cf-af3's pair stack calls it at 128 channels (af3/src/pairtrack.cuh,
// triangleMultiplication -> triOut128 -> triOutRaw on HIP), the interface a candidate kernel implements. See README.md
// for the math and the layouts.
#pragma once
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>

struct TriOutArgs {
  // [C][cs] bf16, channel-major over the padded plane (row q = i * np + j): the contraction's product. Rows outside the
  // n x n square may hold anything.
  const __hip_bfloat16* prod;
  // [cs][C] f16, row-major over the padded plane: the output gate's logits. Rows outside the square may hold anything.
  const __half* t2;
  const float* cnScale;      // [C], the centre norm's
  const float* cnOffset;     // [C]
  const __half* wout;        // [C][C] f16, the output projection
  // [n * n][C], updated in place: pair[i * n + j] += (LN(prod[q]) Wout) * sigmoid(t2[q]). bf16 when pairBf16 (the
  // trunk's pair), else f32. Nothing else may be written.
  float* pair;
  bool pairBf16;
  int n;
  int np;                    // n rounded up to a multiple of 8
  size_t cs;                 // np * np
  int C;                     // 128
  hipStream_t stream;
};

// A candidate: updates pair on args.stream. Asynchronous, like a kernel launch; the harness synchronizes. Must give the
// same result on every call for the same inputs (it may cache data derived from the weights, keyed by their address).
void triOutCandidate(const TriOutArgs& args);
const char* triOutCandidateName();
