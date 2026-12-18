// AMD matrix cores under the mma.sync fragment layouts the kernels are written in: CDNA (MI200, MI300, MI350; LF_MFMA,
// a 64-lane wavefront holding two of the kernels' warps), RDNA3 (gfx11, wave32; LF_WMMA, one warp a wavefront) and
// RDNA4 (gfx12, wave32; LF_WMMA12, the same instruction with other operand layouts). All give the one entry lfMma16816
// the Volta paths in flash.cuh call, so the kernels do not know which.
//
// CDNA (LF_MFMA):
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

#if LF_MFMA || LF_WMMA || LF_WMMA12
typedef float lfFloat4 __attribute__((ext_vector_type(4)));     // (the by-value emulation fallbacks in flash.cuh return it)
#endif

#if LF_MFMA
typedef _Float16 lfHalf4 __attribute__((ext_vector_type(4)));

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
#if TRI_SPIKE_ABLATE      // dev/spike/tri_attn/ablate.cu: one MFMA on the fragments as they are - WRONG results, timing only
  {
    const lfFloat4 c = {d[0], d[1], d[2], d[3]};
    const lfFloat4 e = __builtin_amdgcn_mfma_f32_16x16x16f16(lfHalf4Of(b0, b1), lfHalf4Of(a[0], a[2]), c, 0, 0, 0);
    d[0] = e[0]; d[1] = e[1]; d[2] = e[2]; d[3] = e[3];
    return;
  }
#endif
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
__device__ __forceinline__ void lfMma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) { lfMfma16816(d, a, b0, b1); }
#endif

// RDNA3 (LF_WMMA): a wave32 is one warp, so a warp's m16n8k16 is one v_wmma_f32_16x16x16_f16 with half its columns
// unused, computed transposed - D^T = B^T A^T - so that the eight otherwise idle rows of the result carry a second copy of
// D with its columns in another order (below). The instruction's operand layouts are far from mma.sync's: an A lane
// holds a whole row (16 k, 8 words) and a B lane a whole column, each 16-lane half of the wave holding its own copy (a half
// whose copy is zero computes zeros), and a D lane holds a column at rows 2i + (L >> 4). So every operand word is one
// ds_bpermute gather and the result returns through eight more. Lane roles: L the lane, r = L & 15 its row-or-column,
// R = L >> 4 its half; g = L >> 2 and t = L & 3 the mma.sync group and quad position.
//   WMMA A operand (lane r = Dw row r): B^T row col(r) - column col(r) of B, word i = b0 of mma lane 4 col(r) + i, word
//     4 + i = b1 of that lane. col() takes the eight columns twice, in the two orders that put, for mma lane (g, t), each
//     of its four results at a different element: d0 = D[g][2t] at lane g element t, d1 = D[g][2t+1] at lane 16 + g
//     element (t+1)&3, d2 = D[g+8][2t] at lane 8 + g element 4 + ((t+2)&3), d3 at lane 24 + g element 4 + ((t+3)&3).
//   WMMA B operand (lane r = Dw column r): A^T column r = row r of A, word i = a0 (r < 8) or a1 (r >= 8) of mma lane
//     4 (r & 7) + i, word 4 + i = a2 / a3. Rows r and r + 8 live in the same lanes in different registers, which one
//     gather cannot serve, so each quad first broadcasts a1 (a3) from position i (one DPP) into the lanes whose a0
//     (a2) is not wanted, and the rows >= 8 gather from position i ^ 1.
//   The result: gather e (0..3) reads element e from lane g (d0, when e == t) or 16 + g (d1, when e == (t+1)&3), gather
//     4 + e from lane 8 + g or 24 + g; a 4-way select on t routes the eight gathers to the four results.
// 24 gathers, 8 DPP moves, one WMMA and ~24 selects and adds replace the emulation's 32 shuffles, 64 conversions and 128
// FMAs; and the A-operand words depend on the A fragment alone, so the compiler shares them across the n-tiles a kernel
// multiplies one Q or P fragment with. (Assembling the operands with v_permlane16 / v_permlanex16 pairs instead of
// gathers was measured slower on a W7800: more live registers, 12 to 25% longer folds.) The whole-wave check stays: the
// WMMA writes every lane whatever the exec mask (measured), and a partial wave would gather zeros from idle lanes anyway.
#if LF_WMMA || LF_WMMA12
typedef float lfFloat8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ bool lfWaveWhole() { return __builtin_amdgcn_read_exec_lo() == ~0u; }
__device__ __forceinline__ uint32_t lfGather(uint32_t v, int lane) {
  return (uint32_t)__builtin_amdgcn_ds_bpermute(lane << 2, (int)v);
}
__device__ __forceinline__ float lfSel4(uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, int k) {
  const uint32_t lo = (k & 1) ? g1 : g0, hi = (k & 1) ? g3 : g2;
  return __uint_as_float((k & 2) ? hi : lo);
}
#endif
#if LF_WMMA
typedef _Float16 lfHalf16 __attribute__((ext_vector_type(16)));
// column of B that WMMA A-operand row r carries (the table in the comment above): 0 7 2 1 4 3 6 5 4 3 6 5 0 7 2 1
__device__ __forceinline__ int lfWmmaCol(int r) { return (int)((0x1270563456341270ull >> (4 * r)) & 15); }
// quad position I's value, in every lane of the quad (DPP quad_perm; unconditional, see lfRor8)
template <int I> __device__ __forceinline__ uint32_t lfQuadBcast(uint32_t v) {
  return (uint32_t)__builtin_amdgcn_mov_dpp((int)v, I * 0x55, 0xf, 0xf, true);
}
// words I and 4 + I of both operands; sA = 4 col(r) + I, sB = 4 (r & 7) + (I ^ (r >> 3)), mine = (t == I)
template <int I> __device__ __forceinline__ void lfWmmaWord(uint32_t* A, uint32_t* B, const uint32_t* a, uint32_t b0, uint32_t b1,
                                                            int sA, int sB, bool mine) {
  A[I] = lfGather(b0, sA); A[4 + I] = lfGather(b1, sA);
  const uint32_t q1 = lfQuadBcast<I>(a[1]), q3 = lfQuadBcast<I>(a[3]);
  const uint32_t w0 = mine ? a[0] : q1, w2 = mine ? a[2] : q3;
  B[I] = lfGather(w0, sB); B[4 + I] = lfGather(w2, sB);
}
// d (the mma.sync C/D fragment, f32) += A (a[0..3]) * B (b0, b1) for this warp, the whole wave present
__device__ __forceinline__ void lfWmma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  const int L = __lane_id();
  const int r = L & 15, g = L >> 2, t = L & 3;
  const int sA = 4 * lfWmmaCol(r), sB = 4 * (r & 7), hiRow = (r >> 3) & 1;
  union { uint32_t u[8]; lfHalf16 h; } A, B;
  lfWmmaWord<0>(A.u, B.u, a, b0, b1, sA + 0, sB + (0 ^ hiRow), t == 0);
  lfWmmaWord<1>(A.u, B.u, a, b0, b1, sA + 1, sB + (1 ^ hiRow), t == 1);
  lfWmmaWord<2>(A.u, B.u, a, b0, b1, sA + 2, sB + (2 ^ hiRow), t == 2);
  lfWmmaWord<3>(A.u, B.u, a, b0, b1, sA + 3, sB + (3 ^ hiRow), t == 3);
  const lfFloat8 zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const lfFloat8 e = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A.h, B.h, zero);
  // lane (r, R) element i holds D[r][col(2i + R)] (i < 4) and D[r][col(8 + 2 (i - 4) + R)] (i >= 4)
  const int t1 = (t + 1) & 3, t2 = (t + 2) & 3, t3 = (t + 3) & 3;
  const uint32_t G0 = lfGather(__float_as_uint(e[0]), g + (t1 == 0 ? 16 : 0));
  const uint32_t G1 = lfGather(__float_as_uint(e[1]), g + (t1 == 1 ? 16 : 0));
  const uint32_t G2 = lfGather(__float_as_uint(e[2]), g + (t1 == 2 ? 16 : 0));
  const uint32_t G3 = lfGather(__float_as_uint(e[3]), g + (t1 == 3 ? 16 : 0));
  const uint32_t G4 = lfGather(__float_as_uint(e[4]), 8 + g + (t3 == 0 ? 16 : 0));
  const uint32_t G5 = lfGather(__float_as_uint(e[5]), 8 + g + (t3 == 1 ? 16 : 0));
  const uint32_t G6 = lfGather(__float_as_uint(e[6]), 8 + g + (t3 == 2 ? 16 : 0));
  const uint32_t G7 = lfGather(__float_as_uint(e[7]), 8 + g + (t3 == 3 ? 16 : 0));
  d[0] += lfSel4(G0, G1, G2, G3, t); d[1] += lfSel4(G0, G1, G2, G3, t1);
  d[2] += lfSel4(G4, G5, G6, G7, t2); d[3] += lfSel4(G4, G5, G6, G7, t3);
}
#endif

// RDNA4 (LF_WMMA12): the same instruction and the same transposed scheme, D^T = B^T A^T with the idle rows of the A
// operand carrying the columns of B a second time, under gfx12's operand layouts (measured on a Radeon RX 9070 XT): an A
// or B lane holds half a row or column (8 k as 4 words; the two halves R = L >> 4 of the wave hold k 0-7 and 8-15, nothing
// duplicated) and a D lane holds a column at rows 8R + i. The k order is free, so half R, word i carries the mma.sync
// k-pair of quad position t = 2R + (i & 1), register half hi = i >> 1: every operand word is then one register of one
// source lane, and the operands are half the size of gfx11's. Lane roles as above.
//   WMMA A operand (lane r = Dw row r): B^T row col(r), word i = b_hi of mma lane 4 col(r) + 2R + (i & 1). col() puts
//     the even columns 0 2 4 6 in rows 0-3 and again in rows 4-7, and the odd ones as 7 1 3 5 in rows 8-11 and 12-15, so
//     that lane (r, 0) elements 0-3 hold D[r][0 2 4 6], lane (r, 1) elements 0-3 hold D[r][7 1 3 5], and elements 4-7
//     repeat them: mma lane (g, t)'s d0 is at lane g element t and its d1 at lane 16 + g element (t+1)&3, as on gfx11.
//   WMMA B operand (lane r = Dw column r): A^T column r = row r of A, word i = a[2 hi] (r < 8) or a[2 hi + 1] (r >= 8)
//     of mma lane 4 (r & 7) + 2R + (i & 1). Rows r and r + 8 are two registers of one source lane, so in each quad the
//     positions of the other parity first take a[2 hi + 1] from their neighbour (one DPP quad_perm), and the rows >= 8
//     gather from that neighbour, position 2R + ((i & 1) ^ 1).
//   The result: gather e (0..3) reads element e from lane g (d0, when e == t) or 16 + g (d1, when e == (t+1)&3), gather
//     4 + e reads element 4 + e from lane 8 + g or 24 + g (d2, d3); a 4-way select on t routes them.
// 16 gathers, 4 DPP moves, one WMMA and ~20 selects and adds a call (gfx11's form needs 24 gathers and 8 DPP moves).
// The whole-wave check stays, and matters more here: the WMMA writes every lane whatever the exec mask (measured), and
// since each half of the wave holds half the k range, a half-wave's result would also be wrong for the active lanes.
#if LF_WMMA12
typedef _Float16 lfHalf8 __attribute__((ext_vector_type(8)));
// column of B that WMMA A-operand row r carries (the table in the comment above): 0 2 4 6 0 2 4 6 7 1 3 5 7 1 3 5
__device__ __forceinline__ int lfWmma12Col(int r) { return (int)((0x5317531764206420ull >> (4 * r)) & 15); }
// within each quad, the positions of parity P ^ 1 take the value of their parity-P neighbour: DPP quad_perm [0 0 2 2]
// (P = 0) or [1 1 3 3] (P = 1); unconditional, see lfRor8
template <int P> __device__ __forceinline__ uint32_t lfPairBcast(uint32_t v) {
  return (uint32_t)__builtin_amdgcn_mov_dpp((int)v, P ? 0xf5 : 0xa0, 0xf, 0xf, true);
}
// word I of both operands: hi = I >> 1, P = I & 1; sA = 4 col(r) + 2R, sB = 4 (r & 7) + 2R + (r >> 3), mine = ((t & 1) == P)
template <int I> __device__ __forceinline__ void lfWmma12Word(uint32_t* A, uint32_t* B, const uint32_t* a, uint32_t b0, uint32_t b1,
                                                              int sA, int sB, bool mine) {
  constexpr int hi = I >> 1, P = I & 1;
  A[I] = lfGather(hi ? b1 : b0, sA + P);
  const uint32_t q = lfPairBcast<P>(a[2 * hi + 1]);
  B[I] = lfGather(mine ? a[2 * hi] : q, sB ^ P);
}
// d (the mma.sync C/D fragment, f32) += A (a[0..3]) * B (b0, b1) for this warp, the whole wave present
__device__ __forceinline__ void lfWmma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  const int L = __lane_id();
  const int r = L & 15, R2 = (L >> 4) << 1, g = L >> 2, t = L & 3;
  const int sA = 4 * lfWmma12Col(r) + R2, sB = 4 * (r & 7) + R2 + (r >> 3);
  const bool even = (t & 1) == 0;
  union { uint32_t u[4]; lfHalf8 h; } A, B;
  lfWmma12Word<0>(A.u, B.u, a, b0, b1, sA, sB, even);
  lfWmma12Word<1>(A.u, B.u, a, b0, b1, sA, sB, !even);
  lfWmma12Word<2>(A.u, B.u, a, b0, b1, sA, sB, even);
  lfWmma12Word<3>(A.u, B.u, a, b0, b1, sA, sB, !even);
  const lfFloat8 zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const lfFloat8 e = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A.h, B.h, zero);
  // lane (r, R) element i holds D[r][col(8R + (i & 3))]: columns 0 2 4 6 in the lower half, 7 1 3 5 in the upper
  const int t1 = (t + 1) & 3;
  const uint32_t G0 = lfGather(__float_as_uint(e[0]), g + (t1 == 0 ? 16 : 0));
  const uint32_t G1 = lfGather(__float_as_uint(e[1]), g + (t1 == 1 ? 16 : 0));
  const uint32_t G2 = lfGather(__float_as_uint(e[2]), g + (t1 == 2 ? 16 : 0));
  const uint32_t G3 = lfGather(__float_as_uint(e[3]), g + (t1 == 3 ? 16 : 0));
  const uint32_t G4 = lfGather(__float_as_uint(e[4]), 8 + g + (t1 == 0 ? 16 : 0));
  const uint32_t G5 = lfGather(__float_as_uint(e[5]), 8 + g + (t1 == 1 ? 16 : 0));
  const uint32_t G6 = lfGather(__float_as_uint(e[6]), 8 + g + (t1 == 2 ? 16 : 0));
  const uint32_t G7 = lfGather(__float_as_uint(e[7]), 8 + g + (t1 == 3 ? 16 : 0));
  d[0] += lfSel4(G0, G1, G2, G3, t); d[1] += lfSel4(G0, G1, G2, G3, t1);
  d[2] += lfSel4(G4, G5, G6, G7, t); d[3] += lfSel4(G4, G5, G6, G7, t1);
}
#endif
#if LF_WMMA || LF_WMMA12
__device__ __forceinline__ void lfMma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) { lfWmma16816(d, a, b0, b1); }
#endif
