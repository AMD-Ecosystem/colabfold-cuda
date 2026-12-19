// The diffusion transformer's token attention as cf-af3 calls it (af3/src/diffusion.cuh, diffusionTransformer ->
// flashGrid), the interface a candidate kernel implements. See README.md for the math and the layouts.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>

constexpr int DIFF_HEAD_DIM = 48;     // D: every head of AF3's diffusion transformer is 48 wide
constexpr int DIFF_QUERY_PAD = 128;   // positions of slack past the last row of qkvg (cf-af3 allocates them)

struct DiffAttnArgs {
  // [rows][n][4 W] f16, W = heads * D: per token q, k, v and the gate logits, each W wide, head h at [h D, h D + D)
  const __half* qkvg;
  // [heads][n][biasStride] f16, bias[h][i][j] for query i and key j, in log2 units (the natural-log bias times
  // log2(e)); the columns n..biasStride-1 are padding and may hold anything
  const __half* bias;
  int biasStride;        // n rounded up to a multiple of 32 up to 192 tokens, of 8 above
  const float* qBias;    // [W]: added to q before the scaling (AF3 has no q/k LayerNorm, so cf-af3 always passes it)
  __half* out;           // [rows][n][W] f16
  int n;                 // tokens: the keys and queries of every row
  int heads;             // 16 in AF3's diffusion transformer
  size_t rows;           // the diffusion samples (cf-af3 --samples, 5 by default); the bias is shared by every row
  float scale;           // 1 / sqrt(D), applied to (q + qBias).k in natural-log units
  hipStream_t stream;
};

// A candidate: computes out from qkvg, bias and qBias on args.stream. Asynchronous, like a kernel launch; the
// harness synchronizes. Must not write outside out or keep state that changes its results between calls.
void diffAttnCandidate(const DiffAttnArgs& args);
// a name for the report
const char* diffAttnCandidateName();
