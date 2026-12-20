// The triangle multiplication's output stage as cf-af2 calls it at 128 channels (af2/src/evoformer.cuh,
// triangleMultiplication's fused branch -> triOutRaw<bf16, true> on HIP), the interface a candidate kernel implements.
// See README.md for the math and the layouts.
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
  const float* ob;           // [C], the output projection's bias
  // [n * n][C] f32, updated in place: pair[i * n + j] += (LN(prod[q]) Wout + ob) * sigmoid(t2[q]). Nothing else may be
  // written.
  float* pair;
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
