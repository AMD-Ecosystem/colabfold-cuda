// The triangle multiplication's input stage as ESMFold2's trunk calls it at 256 channels on HIP (ef2/src/trunk.cuh,
// triangle256As<half, float> -> triIn256 -> triIn256K), the interface a candidate kernel implements. See README.md for
// the math and the layouts.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>

struct TriIn256Args {
  const float* pair;         // [n * n][C] f32, pair (i, j) at row i * n + j
  const float* mask;         // [n * n] f32, or null (every pair counts)
  int n;                     // tokens
  int np;                    // n rounded up to a multiple of 8: the padded plane a, b and t2 live in
  size_t cs;                 // np * np, the channel stride of a and b
  int C;                     // 256
  const float* lnScale;      // [C]
  const float* lnOffset;     // [C]
  // [C][4C] f16: columns 0..2C-1 the projection, 2C..4C-1 its gate, each with channel ch's a and b halves at 2ch and
  // 2ch + 1
  const __half* wpg;
  const __half* wg;          // [C][C] f16, the gating linear
  // [C][cs] f16, channel-major over the padded plane: a[ch][i * np + j] = proj[2ch] * sigmoid(gate[2ch]) * mask, and b
  // with 2ch + 1. Every element is written; rows outside the n x n square are zero.
  __half* a;
  __half* b;
  // [cs][C] f16, row-major over the padded plane: the gating linear's output (the output stage's gate logits). Rows
  // outside the n x n square are never read.
  __half* t2;
  hipStream_t stream;
};

// A candidate: writes a, b and t2 on args.stream. Asynchronous, like a kernel launch; the harness synchronizes. Must not
// write outside those buffers, and must give the same result on every call for the same inputs (it may cache data
// derived from the weights, keyed by their address).
void triIn256Candidate(const TriIn256Args& args);
const char* triIn256CandidateName();
