// The template stack's triangle attention as cf-af3's pair track calls it (af3/src/pairtrack.cuh, gridAttention ->
// flashGrid at head width 16), the interface a candidate kernel implements. See README.md for the math and the layouts.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>

constexpr int TMPL_HEAD_DIM = 16;     // D: the template pair stack's heads are 16 wide (64 channels, 4 heads)
constexpr int TMPL_QUERY_PAD = 128;   // positions of slack past the last row of qkvg (cf-af3 allocates them)

struct TmplAttnArgs {
  // [rows][n][4 W] f16, W = heads * D: per position q, k, v and the gate logits, each W wide, head h at [h D, h D + D)
  const __half* qkvg;
  // [heads][n][biasStride] f16, bias[h][i][j] for query i and key j, in log2 units (the natural-log bias times
  // log2(e)); the columns n..biasStride-1 are padding and may hold anything
  const __half* bias;
  int biasStride;        // n rounded up to a multiple of 8
  __half* out;           // [rows][n][W] f16
  int n;                 // tokens: the keys and queries of every row
  int heads;             // 4 in the template pair stack
  size_t rows;           // grid rows in this launch (cf-af3 launches the pair's n rows in chunks)
  float scale;           // 1 / sqrt(D), applied to q.k in natural-log units
  hipStream_t stream;
};

// A candidate: computes out from qkvg and bias on args.stream. Asynchronous, like a kernel launch; the harness
// synchronizes. Must not write outside out or keep state that changes its results between calls.
void tmplAttnCandidate(const TmplAttnArgs& args);
// a name for the report
const char* tmplAttnCandidateName();
