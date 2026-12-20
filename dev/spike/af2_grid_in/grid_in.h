// The triangle attention's input projection at 128 channels as cf-af2 calls it (af2/src/evoformer.cuh,
// triangleAttentionGrid's one pass -> gridInRaw on HIP), the interface a candidate kernel implements. See README.md for
// the math and the layouts.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>

struct GridInArgs {
  const float* pair;         // [n * n][C] f32, pair (a, b) at row a * n + b
  int n;                     // residues
  int C;                     // 128
  const float* lnScale;      // [C]
  const float* lnOffset;     // [C]
  const __half* wq;          // [C][4C] f16: q, k, v and the gate's logits, C columns each
  // [4C], added to out's columns, as cf-af2 passes it: zero on q, k and v, the gate's bias on 3C .. 4C - 1 (the
  // baseline reads only those); or null
  const float* qb;
  // The call's rows, in the attention's (row, position) order: row q (0 <= q < rows) is Q = q0 + q, Q = r * n + s,
  // which reads pair row (r, s), or (s, r) when tr (the column direction reads the pair transposed in place)
  size_t q0, rows;
  bool tr;
  // q, k, v and the gate for rows [wlo, whi) only (whi past rows: to rows): out[(q - wlo)][4C] f16, row-major. Nothing
  // past row whi - wlo of out may be written. cf-af2's call: q0 0, rows n * n, the whole range.
  size_t wlo, whi;
  __half* out;
  // With bias (the first call of a grid attention, which covers every row): LN(row) times wb ([C][16] f16, its columns
  // past heads zero), scaled by log2(e), into bias[h][i][jj] (f16, [heads][n][stride]) for every row, where (i, jj) is
  // (r, s) when swap == tr and (s, r) otherwise (cf-af2 passes swap == tr). The padding columns jj >= n are never
  // written. Null: no bias.
  const __half* wb;
  __half* bias;
  int heads, stride;
  bool swap;
  hipStream_t stream;
};

// A candidate: writes out (and bias) on args.stream. Asynchronous, like a kernel launch; the harness synchronizes. Must
// give the same result on every call for the same inputs (it may cache data derived from the weights, keyed by their
// address as the caller passes them).
void gridInCandidate(const GridInArgs& args);
const char* gridInCandidateName();
