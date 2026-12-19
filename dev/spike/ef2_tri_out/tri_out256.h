// The triangle multiplication's output stage as ESMFold2's trunk calls it at 256 channels on HIP (ef2/src/trunk.cuh,
// triangle256As<half, float> -> triangleOut<4> -> triangleOutRun -> triangleOutK), the interface a candidate kernel
// implements. See README.md for the math and the layouts.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>

struct TriOut256Args {
  // [C][cs] f32, channel-major over the padded plane (row q = i * np + j): the contraction's product. Rows outside the
  // n x n square may hold anything.
  const float* prod;
  // [cs][C] f16, row-major over the padded plane: the output gate's logits. Rows outside the square may hold anything.
  const __half* t2;
  const float* cnScale;      // [C], the centre norm's
  const float* cnOffset;     // [C]
  const __half* wout;        // [C][C] f16, the output projection
  // [n * n][C] f32, updated in place: pair[i * n + j] += (LN(prod[q]) Wout) * sigmoid(t2[q]). Nothing else is written.
  float* pair;
  int n;
  int np;                    // n rounded up to a multiple of 8
  size_t cs;                 // np * np
  int C;                     // 256
  hipStream_t stream;
};

// A candidate: updates pair on args.stream. Asynchronous, like a kernel launch; the harness synchronizes. Must give the
// same result on every call for the same inputs (it may cache data derived from the weights, keyed by their address).
void triOut256Candidate(const TriOut256Args& args);
const char* triOut256CandidateName();
