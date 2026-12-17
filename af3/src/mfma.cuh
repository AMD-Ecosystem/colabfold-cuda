// AMD matrix cores (CDNA: MI200, MI300, MI350) under the mma.sync fragment layouts the kernels are written in.
//
// The kernels' warp is 32 lanes and a CDNA wavefront holds two of them. A warp's m16n8k16 (A 16x16, B 16x8, f32
// accumulate) is one v_mfma_f32_16x16x16_f16 over the whole wavefront, computed transposed - D^T = B^T A^T - so that
// each warp's result lands in its own half: the MFMA's A operand holds warp 0's B^T in rows 0-7 and warp 1's in rows
// 8-15 (shared by both MFMAs), its B operand is one warp's A^T, and rows 0-7 of D^T are warp 0's D, rows 8-15 warp 1's.
// The k dimension is summed, so its order is free: MFMA k-block j (lanes 16j..16j+15) carries k = {2j, 2j+1, 2j+8, 2j+9},
// exactly the two halves a lane of quad position t = j holds (a0/a2 or a1/a3, b0/b1) - so an operand is two 32-bit
// gathers (ds_bpermute) from one source lane, no repacking. Lane roles below: L the wavefront lane, p = L & 15 the
// MFMA row or column, j = L >> 4 its k-block; g = (L >> 2) & 7 and t = L & 3 the mma.sync group and quad position.
//
// 🔴 AN MFMA IGNORES THE EXEC MASK WHEN IT WRITES: issued while only one warp of the wavefront is active, it overwrites
// the other warp's registers (measured on an MI300X: lanes 32-63's accumulators changed under exec = lanes 0-31).
// Every entry therefore checks that the whole wavefront is here, and falls back to the shuffle emulation when it is
// not (a warp alone in a branch; the emulation is correct for 32 lanes). The check is one scalar compare.
#pragma once
#include <cstdint>

#if LF_MFMA
typedef _Float16 lfHalf4 __attribute__((ext_vector_type(4)));
typedef float lfFloat4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ bool lfWaveWhole() { return __builtin_amdgcn_read_exec() == ~0ull; }
__device__ __forceinline__ uint32_t lfGather(uint32_t v, int lane) {
  return (uint32_t)__builtin_amdgcn_ds_bpermute(lane << 2, (int)v);
}
__device__ __forceinline__ lfHalf4 lfHalf4Of(uint32_t lo, uint32_t hi) {
  union { uint32_t u[2]; lfHalf4 h; } x; x.u[0] = lo; x.u[1] = hi; return x.h;
}
// d (the mma.sync C/D fragment, f32) += A (a[0..3]) * B (b0, b1), for both warps of the wavefront at once
__device__ __forceinline__ void lfMfma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  const int L = __lane_id();
  const int p = L & 15, j = L >> 4, g = (L >> 2) & 7, t = L & 3;
  const bool lo32 = L < 32, pLo = p < 8;
  // the MFMA's A operand: B^T of warp p >> 3, column n = p & 7, k-block j - lane 4n + j of that warp, its b0 and b1
  const int sB = ((p >> 3) << 5) + ((p & 7) << 2) + j;
  const lfHalf4 bt = lfHalf4Of(lfGather(b0, sB), lfGather(b1, sB));
  // the B operand of warp w's MFMA: A_w^T, row m = p, k-block j - lane 4(m & 7) + j of warp w, (a0, a2) for m < 8 and
  // (a1, a3) above. Four gathers serve both warps: a source lane exports the register its reader of the round wants
  const int s0 = ((p & 7) << 2) + j, s1 = s0 + 32;
  const int own = pLo ? s0 : s1, other = pLo ? s1 : s0;
  const uint32_t r0 = lfGather(lo32 ? a[0] : a[1], own), r1 = lfGather(lo32 ? a[2] : a[3], own);
  const uint32_t r2 = lfGather(lo32 ? a[1] : a[0], other), r3 = lfGather(lo32 ? a[3] : a[2], other);
  const lfHalf4 at0 = lfHalf4Of(pLo ? r0 : r2, pLo ? r1 : r3), at1 = lfHalf4Of(pLo ? r2 : r0, pLo ? r3 : r1);
  const lfFloat4 zero = {0.f, 0.f, 0.f, 0.f};
  const lfFloat4 e0 = __builtin_amdgcn_mfma_f32_16x16x16f16(bt, at0, zero, 0, 0, 0);
  const lfFloat4 e1 = __builtin_amdgcn_mfma_f32_16x16x16f16(bt, at1, zero, 0, 0, 0);
  // lane L now holds D_w[m = p][n = 4 (j & 1) + i] (w = 0 from e0 in lanes 0-31, w = 1 from e1 in lanes 32-63); the
  // mma.sync lane (g, t) wants rows g and g + 8 at columns 2t, 2t + 1: lanes 32w + g + 16 (t >> 1) and 8 above it,
  // registers 2 (t & 1), 2 (t & 1) + 1 - again four gathers, the source choosing the register by the round
  const float E0 = lo32 ? e0[0] : e1[0], E1 = lo32 ? e0[1] : e1[1], E2 = lo32 ? e0[2] : e1[2], E3 = lo32 ? e0[3] : e1[3];
  const bool tEven = (t & 1) == 0;
  const int lowRow = (L & 32) + g + ((t >> 1) << 4), highRow = lowRow + 8;
  const int q01 = tEven ? lowRow : highRow, q23 = tEven ? highRow : lowRow;
  const float z0 = __uint_as_float(lfGather(__float_as_uint(pLo ? E0 : E2), q01));
  const float z1 = __uint_as_float(lfGather(__float_as_uint(pLo ? E1 : E3), q01));
  const float z2 = __uint_as_float(lfGather(__float_as_uint(pLo ? E2 : E0), q23));
  const float z3 = __uint_as_float(lfGather(__float_as_uint(pLo ? E3 : E1), q23));
  d[0] += tEven ? z0 : z2; d[1] += tEven ? z1 : z3; d[2] += tEven ? z2 : z0; d[3] += tEven ? z3 : z1;
}
#endif
