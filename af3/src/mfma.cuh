// AMD matrix cores (CDNA: MI200, MI300, MI350) under the mma.sync fragment layouts the kernels are written in.
//
// The kernels' warp is 32 lanes and a CDNA wavefront holds two of them. A warp's m16n8k16 (A 16x16, B 16x8, f32
// accumulate) is one v_mfma_f32_16x16x16_f16 over the whole wavefront, computed transposed - D^T = B^T A^T - so that
// each warp's result lands in its own half: the MFMA's A operand holds warp 0's B^T in rows 0-7 and warp 1's in rows
// 8-15 (shared by both MFMAs), its B operand is one warp's A^T, and rows 0-7 of D^T are warp 0's D, rows 8-15 warp 1's.
// The k dimension is summed, so its order is free: MFMA k-block j (lanes 16j..16j+15) carries k = {2j, 2j+1, 2j+8, 2j+9},
// exactly the two halves a lane of quad position t = j holds (a0/a2 or a1/a3, b0/b1) - so an operand is two 32-bit
// gathers (ds_bpermute) from one source lane, no repacking. Ten gathers, four DPP moves and twelve selects and adds a
// wavefront replace the emulation's 32 shuffles, 64 conversions and 128 FMAs. Lane roles below: L the wavefront lane, p = L & 15 the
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
// lane p ^ 8 within each 16-lane row (DPP row_ror:8). Every lane must execute it: a DPP read from a lane the exec mask has
// off yields 0, and a conditional around the call becomes exactly such a mask (the compiler keeps a convergent op in its branch)
__device__ __forceinline__ float lfRor8(float v) { return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x128, 0xf, 0xf, true)); }
// d (the mma.sync C/D fragment, f32) += A (a[0..3]) * B (b0, b1), for both warps of the wavefront at once
__device__ __forceinline__ void lfMfma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  const int L = __lane_id();
  const int p = L & 15, j = L >> 4, g = (L >> 2) & 7, t = L & 3, p3 = (L >> 3) & 1, w = L >> 5;
  // the MFMA's A operand: B^T of warp p >> 3, column n = p & 7, k-block j - lane 4n + j of that warp, its b0 and b1
  const int sB = (p3 << 5) + ((p & 7) << 2) + j;
  const lfHalf4 bt = lfHalf4Of(lfGather(b0, sB), lfGather(b1, sB));
  // the B operands, two matrices whose columns are rows of A: P[p] = p < 8 ? A_0[p] : A_1[p - 8] and Q[p] = p < 8 ? A_1[p + 8]
  // : A_0[p]. Four plain gathers: (a0, a2) from lane sB (rows g of warp p3) and (a1, a3) from the same lane of the other warp
  // (rows g + 8). Each warp's product is one MFMA with the useful half of its result where p3 == w, the other MFMA's elsewhere,
  // and warp 1's rows land swapped (p ^ 8) - which the gather back absorbs - so no lane selects an operand register
  const int sY = sB ^ 32;
  const uint32_t r0 = lfGather(a[0], sB), r2 = lfGather(a[2], sB), r1 = lfGather(a[1], sY), r3 = lfGather(a[3], sY);
  const lfFloat4 zero = {0.f, 0.f, 0.f, 0.f};
  const lfFloat4 eP = __builtin_amdgcn_mfma_f32_16x16x16f16(bt, lfHalf4Of(r0, r2), zero, 0, 0, 0);
  const lfFloat4 eQ = __builtin_amdgcn_mfma_f32_16x16x16f16(bt, lfHalf4Of(r1, r3), zero, 0, 0, 0);
  // lane (p, j) now holds D_w[row p ^ 8w][column 4 (j & 1) + i] (w = L >> 5), from eP where p3 == w and eQ elsewhere
  const bool useP = p3 == w;
  const float u0 = useP ? eP[0] : eQ[0], u1 = useP ? eP[1] : eQ[1], u2 = useP ? eP[2] : eQ[2], u3 = useP ? eP[3] : eQ[3];
  // exchange with lane p ^ 8, which holds the other of rows g and g + 8: afterwards (o0, o1) are row g and (o2, o3) row g + 8
  // at columns 4 (j & 1) + 2h, + 1, where h = p3 ^ w says which row this lane had - the fragment of mma.sync lane (g, t = 2 (j & 1) + h)
  const float x0 = lfRor8(u0), x1 = lfRor8(u1), x2 = lfRor8(u2), x3 = lfRor8(u3);     // (unconditional, see lfRor8)
  const bool h = (p3 ^ w) != 0;
  const float o0 = h ? x2 : u0, o1 = h ? x3 : u1, o2 = h ? u2 : x0, o3 = h ? u3 : x1;
  // the gather back: mma.sync lane (g, t) reads all four from lane (w, j0 = t >> 1, h = (t & 1) ^ w, g)
  const int src = ((L & 32) + (t << 3) + g) ^ ((L >> 2) & 8);
  d[0] += __uint_as_float(lfGather(__float_as_uint(o0), src)); d[1] += __uint_as_float(lfGather(__float_as_uint(o1), src));
  d[2] += __uint_as_float(lfGather(__float_as_uint(o2), src)); d[3] += __uint_as_float(lfGather(__float_as_uint(o3), src));
}
#endif
