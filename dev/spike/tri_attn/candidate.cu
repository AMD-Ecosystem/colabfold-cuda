// Native CDNA MFMA triangle attention kernel (v_mfma_f32_32x32x16_f16 on gfx950,
// v_mfma_f32_32x32x8_f16 fallback on gfx942).
//
// Layout & dataflow (zero cross-lane fragment shuffles between QK^T and PV):
//   We compute S^T = K * Q^T and O^T = V^T * P^T on 32x32 tiles per wave64:
//   - Q (32 dims x 32 queries, operand B of S^T) stays resident in registers (8 VGPRs/row).
//     Lane L holds query col = L & 31, and dims (L >> 5) * 8 + [0..7] (+16 for second step).
//   - K (32 keys x 32 dims, operand A of S^T) is staged in LDS with:
//     (a) Key-row permutation rPhysK32(j) = (j & 3) | ((j & 16) >> 2) | ((j & 12) << 1).
//         Because 32x32 MFMA C/D maps L < 32 to rows {0..3, 8..11, 16..19, 24..27} and L >= 32
//         to {4..7, 12..15, 20..23, 28..31}, this 3-bit rotate makes L < 32 receive contiguous
//         logical keys 0..15 and L >= 32 receive logical keys 16..31:
//           * bias[h][q][j0 + halfW*16 + 0..15] is two 128-bit coalesced vector loads.
//           * Softmax max and sum reductions need only one v_permlane32_swap_b32 (2 halves).
//           * P[0..7] on L < 32 and P[16..23] on L >= 32 form operand B of O^T step 0 directly;
//             P[8..15] / P[24..31] form step 1 directly (zero register shuffles).
//     (b) 4-chunk XOR bank swizzle swizzleK32(r, c8) = c8 ^ ((r >> 2) & 3) for 0 LDS conflicts.
//   - V (BK keys x 32 dims, operand A of O^T = V^T * P^T) is stored row-major and unswizzled in
//     LDS on gfx950, then read transposed via ds_read_b64_tr_b16 (each 16-lane group transposes
//     a 4x16 block into 16x4 with all 64 CDNA4 LDS banks hit once per 32-lane phase). On gfx942,
//     V is transposed on write into padded LDS[D][BK + 8].
//   - Each block processes RR = 2 rows simultaneously for the same (head, qBlock), sharing bias
//     loads and f16->f32 conversions across both rows in registers. Workgroups are swizzled in
//     superblocks of 16 row-groups (32 rows) so bias stays hot in L2 while the active K/V working
//     set fits in the last-level cache.
//   - Bias loads for the current BK = 64 tile are issued before the unconditional next-tile K/V
//     prefetch so AMDGPU's in-order VMEM FIFO waits only on fast L2 bias loads (vmcnt > 0) while
//     K/V streams from memory behind all 4 sub-tile MFMAs and softmaxes.
//   - Lazy warp-uniform online softmax rescaling: when all 64 lanes stay within +4 log2-units of
//     their running rowMax, P = exp2(S - rowMax) <= 16.0 fits in f16 without overflow or mantissa
//     loss, skipping permlane32_swap, exp2(oldMax - newMax), and 8 packed oAcc rescaling muls.

#include "tri_attn.h"
#include <cmath>
#include <cstdint>

namespace {

using fp16x4  = __fp16 __attribute__((__vector_size__(4 * sizeof(__fp16))));
using fp16x8  = __fp16 __attribute__((__vector_size__(8 * sizeof(__fp16))));
using fp32x2  = float __attribute__((ext_vector_type(2)));
using fp32x16 = float __attribute__((__vector_size__(16 * sizeof(float))));

static constexpr float kLog2e = 1.44269504088896340736f;
static constexpr float kLazyRescaleMargin = 4.0f;  // P <= exp2(4) = 16.0 in f16 (max 65504)

__device__ __forceinline__ float fmax3(float a, float b, float c) {
  return fmaxf(fmaxf(a, b), c);
}

__device__ __forceinline__ float swap32Max(float v) {
#if defined(__gfx950__)
  uint32_t u = __float_as_uint(v);
  auto r = __builtin_amdgcn_permlane32_swap(u, u, false, false);
  return fmaxf(__uint_as_float(r[0]), __uint_as_float(r[1]));
#else
  int lane = threadIdx.x & 63;
  float p = __uint_as_float(__builtin_amdgcn_ds_bpermute((lane ^ 32) << 2, __float_as_uint(v)));
  return fmaxf(v, p);
#endif
}

__device__ __forceinline__ float swap32Sum(float v) {
#if defined(__gfx950__)
  uint32_t u = __float_as_uint(v);
  auto r = __builtin_amdgcn_permlane32_swap(u, u, false, false);
  return __uint_as_float(r[0]) + __uint_as_float(r[1]);
#else
  int lane = threadIdx.x & 63;
  float p = __uint_as_float(__builtin_amdgcn_ds_bpermute((lane ^ 32) << 2, __float_as_uint(v)));
  return v + p;
#endif
}

__device__ __forceinline__ fp32x16 mfma32x32x16(fp16x8 a, fp16x8 b, fp32x16 c) {
#if defined(__gfx950__)
  return __builtin_amdgcn_mfma_f32_32x32x16_f16(a, b, c, 0, 0, 0);
#else
  fp16x4 a0 = {a[0], a[1], a[2], a[3]};
  fp16x4 a1 = {a[4], a[5], a[6], a[7]};
  fp16x4 b0 = {b[0], b[1], b[2], b[3]};
  fp16x4 b1 = {b[4], b[5], b[6], b[7]};
  c = __builtin_amdgcn_mfma_f32_32x32x8f16(a0, b0, c, 0, 0, 0);
  return __builtin_amdgcn_mfma_f32_32x32x8f16(a1, b1, c, 0, 0, 0);
#endif
}

__device__ __forceinline__ fp16x8 uint4ToFp16x8(uint4 u) {
  fp16x8 v;
  __builtin_memcpy(&v, &u, sizeof(v));
  return v;
}

__device__ __forceinline__ uint32_t pack2Half(float a, float b) {
  __half2 h2 = __floats2half2_rn(a, b);
  uint32_t u;
  __builtin_memcpy(&u, &h2, sizeof(u));
  return u;
}

#if defined(__gfx950__)
__device__ __forceinline__ fp16x4 dsReadTr16(const __half* smemPtr) {
  auto* p = (__attribute__((address_space(3))) fp16x4*)(smemPtr);
  return __builtin_amdgcn_ds_read_tr16_b64_v4f16(p);
}

__device__ __forceinline__ fp16x8 packFp16x8(const fp16x4& lo, const fp16x4& hi) {
  fp16x8 out;
  out[0] = lo[0]; out[1] = lo[1]; out[2] = lo[2]; out[3] = lo[3];
  out[4] = hi[0]; out[5] = hi[1]; out[6] = hi[2]; out[7] = hi[3];
  return out;
}
#endif

__device__ __forceinline__ int rPhysK32(int j) {
  return (j & 3) | ((j & 16) >> 2) | ((j & 12) << 1);
}

__device__ __forceinline__ int swizzleK32(int r, int c8) {
  return c8 ^ ((r >> 2) & 3);
}

// Templated over head dim D (multiple of 32), warps per block, rows per block RR, and key tile BK.
template <int D, int WARPS, int RR, int BK>
__global__
#if defined(__gfx950__)
__launch_bounds__(WARPS * 64, 3)
#else
__launch_bounds__(WARPS * 64)
#endif
void triAttnMfma32K(
    const __half* __restrict__ qkvg,
    const __half* __restrict__ bias,
    __half* __restrict__ out,
    int n, int heads, int biasStride, int rows, float scaleLog2e) {
  static_assert(D % 32 == 0, "D must be a multiple of 32");
  static_assert(BK == 32 || BK == 64, "BK must be 32 or 64");
  constexpr int BQ = WARPS * 32;
  constexpr int NUM_THREADS = WARPS * 64;
  constexpr int K_SUBS = BK / 32;
  constexpr int D_STEPS = D / 16;      // 16-elem K steps for S^T = K * Q^T
  constexpr int O_TILES = D / 32;      // 32-dim output tiles for O^T = V^T * P^T
  constexpr int D_CHUNKS = D / 8;      // 128-bit chunks per token per head
  constexpr int BK_SHIFT = (BK == 64 ? 6 : 5);
  constexpr int SW_ROWS = 16;          // 16 row-groups (32 rows) per superblock

  const int numQBlocks = (n + BQ - 1) / BQ;
  const int numRowGroups = (rows + RR - 1) / RR;

  // Row-superblock swizzle: keeps bias hot in L2 across SW_ROWS row-groups while keeping
  // the active K/V rows within the last-level cache across q-blocks.
  const int lin = blockIdx.x;
  const int rowSuper = lin / (heads * numQBlocks * SW_ROWS);
  const int remSuper = lin - rowSuper * (heads * numQBlocks * SW_ROWS);
  const int rgBase = rowSuper * SW_ROWS;
  const int rgCount = min(SW_ROWS, numRowGroups - rgBase);
  const int qh = remSuper / rgCount;
  const int rg = rgBase + (remSuper - qh * rgCount);
  const int h = qh / numQBlocks;
  const int qb = qh - h * numQBlocks;

  const int rowBase = rg * RR;
  const int tid = threadIdx.x;
  const int warp = tid >> 6;
  const int lane = tid & 63;
  const int qLane = lane & 31;
  const int halfW = lane >> 5;

  const size_t W = (size_t)heads * D;
  const size_t qkvgTokenStride = 4 * W;
  const size_t qkvgRowStride = (size_t)n * qkvgTokenStride;
  const size_t outRowStride = (size_t)n * W;

  const __half* rowKBase[RR];
  fp16x8 qFrag[RR][D_STEPS];
  const int qi = qb * BQ + warp * 32 + qLane;
  const __half* biasRowPtr =
      bias + ((size_t)h * (size_t)n + (size_t)(qi < n ? qi : 0)) * (size_t)biasStride;

#pragma unroll
  for (int r = 0; r < RR; ++r) {
    const int rClamped = min(rowBase + r, rows - 1);
    const __half* rowPtr = qkvg + (size_t)rClamped * qkvgRowStride + (size_t)h * D;
    rowKBase[r] = rowPtr + W;
    if (qi < n) {
      const __half* qPtr = rowPtr + (size_t)qi * qkvgTokenStride;
#pragma unroll
      for (int ds = 0; ds < D_STEPS; ++ds) {
        qFrag[r][ds] = uint4ToFp16x8(*reinterpret_cast<const uint4*>(qPtr + ds * 16 + halfW * 8));
      }
    } else {
      uint4 z = {0, 0, 0, 0};
#pragma unroll
      for (int ds = 0; ds < D_STEPS; ++ds) qFrag[r][ds] = uint4ToFp16x8(z);
    }
  }

  __shared__ __half smemK[2][RR][BK][D];
#if defined(__gfx950__)
  __shared__ __half smemV[2][RR][BK][D];
#else
  constexpr int VT_STRIDE = BK + 8;
  __shared__ __half smemVt[2][RR][D][VT_STRIDE];
#endif

  constexpr int TOTAL_CHUNKS = RR * BK * D_CHUNKS;
  constexpr int KV_CHUNKS = 2 * TOTAL_CHUNKS;
  constexpr int ITERS = (KV_CHUNKS + NUM_THREADS - 1) / NUM_THREADS;
  constexpr bool EXACT_DIV = (KV_CHUNKS % NUM_THREADS == 0);
  uint4 regBuf[ITERS];

  auto fetchKVFull = [&](int jTile) {
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
      const int idx = tid + it * NUM_THREADS;
      if (EXACT_DIV || idx < KV_CHUNKS) {
        const bool isV = idx >= TOTAL_CHUNKS;
        const int loc = isV ? (idx - TOTAL_CHUNKS) : idx;
        const int c8 = loc & (D_CHUNKS - 1);
        const int rk = loc / D_CHUNKS;
        const int jLoc = rk & (BK - 1);
        const int r = (RR == 1) ? 0 : (rk >> BK_SHIFT);
        const __half* base = rowKBase[r] + (isV ? W : 0);
        regBuf[it] =
            *reinterpret_cast<const uint4*>(base + (size_t)(jTile + jLoc) * qkvgTokenStride + c8 * 8);
      }
    }
  };

  auto fetchKVTail = [&](int jTile) {
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
      const int idx = tid + it * NUM_THREADS;
      if (EXACT_DIV || idx < KV_CHUNKS) {
        const bool isV = idx >= TOTAL_CHUNKS;
        const int loc = isV ? (idx - TOTAL_CHUNKS) : idx;
        const int c8 = loc & (D_CHUNKS - 1);
        const int rk = loc / D_CHUNKS;
        const int jLoc = rk & (BK - 1);
        const int r = (RR == 1) ? 0 : (rk >> BK_SHIFT);
        if (jTile + jLoc < n) {
          const __half* base = rowKBase[r] + (isV ? W : 0);
          regBuf[it] =
              *reinterpret_cast<const uint4*>(base + (size_t)(jTile + jLoc) * qkvgTokenStride + c8 * 8);
        } else {
          regBuf[it] = {0, 0, 0, 0};
        }
      }
    }
  };

  auto storeKV = [&](int buf) {
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
      const int idx = tid + it * NUM_THREADS;
      if (EXACT_DIV || idx < KV_CHUNKS) {
        const bool isV = idx >= TOTAL_CHUNKS;
        const int loc = isV ? (idx - TOTAL_CHUNKS) : idx;
        const int c8 = loc & (D_CHUNKS - 1);
        const int rk = loc / D_CHUNKS;
        const int jLoc = rk & (BK - 1);
        const int r = (RR == 1) ? 0 : (rk >> BK_SHIFT);
        if (!isV) {
          const int subBase = jLoc & ~31;
          const int rPhys = subBase + rPhysK32(jLoc & 31);
          const int sc = (c8 & ~3) | swizzleK32(rPhys, c8 & 3);
          *reinterpret_cast<uint4*>(&smemK[buf][r][rPhys][sc * 8]) = regBuf[it];
        } else {
#if defined(__gfx950__)
          *reinterpret_cast<uint4*>(&smemV[buf][r][jLoc][c8 * 8]) = regBuf[it];
#else
          const __half* vh = reinterpret_cast<const __half*>(&regBuf[it]);
#pragma unroll
          for (int k = 0; k < 8; ++k) smemVt[buf][r][c8 * 8 + k][jLoc] = vh[k];
#endif
        }
      }
    }
  };

  fp32x16 oAcc[RR][O_TILES];
  float rowMax[RR];
  fp32x2 rowSum2[RR];
#pragma unroll
  for (int r = 0; r < RR; ++r) {
#pragma unroll
    for (int ot = 0; ot < O_TILES; ++ot) oAcc[r][ot] = fp32x16{0};
    rowMax[r] = -1e30f;
    rowSum2[r] = fp32x2{0.f, 0.f};
  }

  const int fullTiles = n / BK;
  const bool hasTail = (n - fullTiles * BK) > 0;
  int kSc[D_STEPS];
#pragma unroll
  for (int ds = 0; ds < D_STEPS; ++ds) {
    const int c8 = ds * 2 + halfW;
    kSc[ds] = ((c8 & ~3) | swizzleK32(qLane, c8 & 3)) * 8;
  }

#if defined(__gfx950__)
  const int g16 = lane >> 4;
  const int t16 = lane & 15;
  const int vRowOff0 = (g16 >> 1) * 16 + (t16 >> 2);
  const int vColOff = (g16 & 1) * 16 + (t16 & 3) * 4;
#endif

  auto accumulatePV = [&](int buf, int r, int kOff, uint4 p0u, uint4 p1u) {
    const fp16x8 p0 = uint4ToFp16x8(p0u);
    const fp16x8 p1 = uint4ToFp16x8(p1u);
#pragma unroll
    for (int ot = 0; ot < O_TILES; ++ot) {
#if defined(__gfx950__)
      const int dBase = ot * 32 + vColOff;
      fp16x4 va0 = dsReadTr16(&smemV[buf][r][kOff + vRowOff0 + 0][dBase]);
      fp16x4 va1 = dsReadTr16(&smemV[buf][r][kOff + vRowOff0 + 4][dBase]);
      oAcc[r][ot] = mfma32x32x16(packFp16x8(va0, va1), p0, oAcc[r][ot]);

      fp16x4 vb0 = dsReadTr16(&smemV[buf][r][kOff + vRowOff0 + 8][dBase]);
      fp16x4 vb1 = dsReadTr16(&smemV[buf][r][kOff + vRowOff0 + 12][dBase]);
      oAcc[r][ot] = mfma32x32x16(packFp16x8(vb0, vb1), p1, oAcc[r][ot]);
#else
      const int dRow = ot * 32 + qLane;
      fp16x8 v0 = uint4ToFp16x8(*reinterpret_cast<const uint4*>(&smemVt[buf][r][dRow][kOff + halfW * 16]));
      oAcc[r][ot] = mfma32x32x16(v0, p0, oAcc[r][ot]);
      fp16x8 v1 = uint4ToFp16x8(*reinterpret_cast<const uint4*>(&smemVt[buf][r][dRow][kOff + halfW * 16 + 8]));
      oAcc[r][ot] = mfma32x32x16(v1, p1, oAcc[r][ot]);
#endif
    }
  };

  auto runSubWithBias = [&](int buf, int ks, uint4 bRaw0, uint4 bRaw1) {
    const int kOff = ks * 32;
    const fp32x2 vScale{scaleLog2e, scaleLog2e};
    fp32x2 bF[8];
    bool biasConverted = false;

#pragma unroll
    for (int r = 0; r < RR; ++r) {
      fp32x16 acc{0};
#pragma unroll
      for (int ds = 0; ds < D_STEPS; ++ds) {
        fp16x8 kFrag =
            uint4ToFp16x8(*reinterpret_cast<const uint4*>(&smemK[buf][r][kOff + qLane][kSc[ds]]));
        acc = mfma32x32x16(kFrag, qFrag[r][ds], acc);
      }

      if (!biasConverted) {
        const __half2* h0 = reinterpret_cast<const __half2*>(&bRaw0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&bRaw1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float2 f0 = __half22float2(h0[i]);
          float2 f1 = __half22float2(h1[i]);
          bF[i]     = fp32x2{f0.x, f0.y};
          bF[i + 4] = fp32x2{f1.x, f1.y};
        }
        biasConverted = true;
      }

      fp32x2 s2[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s2[i] = fp32x2{acc[2 * i], acc[2 * i + 1]} * vScale + bF[i];
      }

      float m0 = fmax3(s2[0][0], s2[0][1], s2[1][0]);
      float m1 = fmax3(s2[1][1], s2[2][0], s2[2][1]);
      float m2 = fmax3(s2[3][0], s2[3][1], s2[4][0]);
      float m3 = fmax3(s2[4][1], s2[5][0], s2[5][1]);
      float m4 = fmax3(s2[6][0], s2[6][1], s2[7][0]);
      float tileMax = fmax3(fmax3(m0, m1, m2), fmax3(m3, m4, s2[7][1]), s2[7][1]);

      float useMax = rowMax[r];
      if (__any(tileMax > useMax + kLazyRescaleMargin)) {
        float newMax = swap32Max(fmaxf(tileMax, useMax));
        float rescale = exp2f(useMax - newMax);
        useMax = newMax;
        rowMax[r] = newMax;
        const fp32x2 vRes{rescale, rescale};
        rowSum2[r] = rowSum2[r] * vRes;
#pragma unroll
        for (int ot = 0; ot < O_TILES; ++ot) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            fp32x2 o2 = fp32x2{oAcc[r][ot][2 * i], oAcc[r][ot][2 * i + 1]} * vRes;
            oAcc[r][ot][2 * i] = o2[0];
            oAcc[r][ot][2 * i + 1] = o2[1];
          }
        }
      }

      const fp32x2 vNegMax{-useMax, -useMax};
      uint32_t ph[8];
      fp32x2 sumA{0.f, 0.f}, sumB{0.f, 0.f};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        fp32x2 d = s2[i] + vNegMax;
        fp32x2 e{exp2f(d[0]), exp2f(d[1])};
        ph[i] = pack2Half(e[0], e[1]);
        if ((i & 1) == 0) sumA = sumA + e;
        else              sumB = sumB + e;
      }
      rowSum2[r] = rowSum2[r] + (sumA + sumB);

      accumulatePV(buf, r, kOff, uint4{ph[0], ph[1], ph[2], ph[3]}, uint4{ph[4], ph[5], ph[6], ph[7]});
    }
  };

  auto processSubTail = [&](int buf, int ks, int jSub) {
    const int kOff = ks * 32;
    const int jBase = jSub + halfW * 16;
    float bF[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      bF[k] = (jBase + k < n) ? __half2float(biasRowPtr[jBase + k]) : -1e30f;
    }
#pragma unroll
    for (int r = 0; r < RR; ++r) {
      fp32x16 acc{0};
#pragma unroll
      for (int ds = 0; ds < D_STEPS; ++ds) {
        fp16x8 kFrag =
            uint4ToFp16x8(*reinterpret_cast<const uint4*>(&smemK[buf][r][kOff + qLane][kSc[ds]]));
        acc = mfma32x32x16(kFrag, qFrag[r][ds], acc);
      }
      float sF[16];
      float locMax = rowMax[r];
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        sF[k] = (jBase + k < n) ? (acc[k] * scaleLog2e + bF[k]) : -1e30f;
        locMax = fmaxf(locMax, sF[k]);
      }
      float newMax = swap32Max(locMax);
      float rescale = exp2f(rowMax[r] - newMax);
      rowMax[r] = newMax;
      uint32_t ph[8];
      float sEven = 0.f, sOdd = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float e0 = (jBase + 2 * i     < n) ? exp2f(sF[2 * i]     - newMax) : 0.f;
        float e1 = (jBase + 2 * i + 1 < n) ? exp2f(sF[2 * i + 1] - newMax) : 0.f;
        ph[i] = pack2Half(e0, e1);
        sEven += e0;
        sOdd += e1;
      }
      rowSum2[r] = rowSum2[r] * fp32x2{rescale, rescale} + fp32x2{sEven, sOdd};
#pragma unroll
      for (int ot = 0; ot < O_TILES; ++ot) {
#pragma unroll
        for (int k = 0; k < 16; ++k) oAcc[r][ot][k] *= rescale;
      }
      accumulatePV(buf, r, kOff, uint4{ph[0], ph[1], ph[2], ph[3]}, uint4{ph[4], ph[5], ph[6], ph[7]});
    }
  };

  int buf = 0;
  if (fullTiles > 0) {
    fetchKVFull(0);
    storeKV(0);
  } else if (hasTail) {
    fetchKVTail(0);
    storeKV(0);
  }
  __syncthreads();

  // Branchless interior loop: issue tile t's bias loads before unconditional tile t+1 K/V prefetch.
  for (int t = 0; t < fullTiles - 1; ++t) {
    const int jTile = t * BK;
    uint4 b0[K_SUBS], b1[K_SUBS];
#pragma unroll
    for (int ks = 0; ks < K_SUBS; ++ks) {
      b0[ks] = *reinterpret_cast<const uint4*>(biasRowPtr + jTile + ks * 32 + halfW * 16);
      b1[ks] = *reinterpret_cast<const uint4*>(biasRowPtr + jTile + ks * 32 + halfW * 16 + 8);
    }
    __builtin_amdgcn_sched_barrier(0);
    fetchKVFull((t + 1) * BK);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int ks = 0; ks < K_SUBS; ++ks) {
      runSubWithBias(buf, ks, b0[ks], b1[ks]);
    }
    storeKV(buf ^ 1);
    __syncthreads();
    buf ^= 1;
  }

  // Peeled last full tile (prefetches tail if present).
  if (fullTiles > 0) {
    const int jTile = (fullTiles - 1) * BK;
    uint4 b0[K_SUBS], b1[K_SUBS];
#pragma unroll
    for (int ks = 0; ks < K_SUBS; ++ks) {
      b0[ks] = *reinterpret_cast<const uint4*>(biasRowPtr + jTile + ks * 32 + halfW * 16);
      b1[ks] = *reinterpret_cast<const uint4*>(biasRowPtr + jTile + ks * 32 + halfW * 16 + 8);
    }
    __builtin_amdgcn_sched_barrier(0);
    if (hasTail) fetchKVTail(fullTiles * BK);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int ks = 0; ks < K_SUBS; ++ks) {
      runSubWithBias(buf, ks, b0[ks], b1[ks]);
    }
    if (hasTail) {
      storeKV(buf ^ 1);
      __syncthreads();
      buf ^= 1;
    }
  }

  // Partial tail tile (n % BK != 0).
  if (hasTail) {
    const int jTile = fullTiles * BK;
#pragma unroll
    for (int ks = 0; ks < K_SUBS; ++ks) {
      if (jTile + ks * 32 < n) processSubTail(buf, ks, jTile + ks * 32);
    }
  }

  // Epilogue: 1-op cross-half rowSum reduction, normalize, apply sigmoid(gate), store.
#pragma unroll
  for (int r = 0; r < RR; ++r) {
    float sLoc = rowSum2[r][0] + rowSum2[r][1];
    float invSum = 1.f / swap32Sum(sLoc);
    if (rowBase + r >= rows || qi >= n) continue;
    const __half* gPtr = qkvg + (size_t)(rowBase + r) * qkvgRowStride +
                         (size_t)qi * qkvgTokenStride + (size_t)h * D + 3 * W;
    __half* oPtr = out + (size_t)(rowBase + r) * outRowStride + (size_t)qi * W + (size_t)h * D;
#pragma unroll
    for (int ot = 0; ot < O_TILES; ++ot) {
#pragma unroll
      for (int blk = 0; blk < 4; ++blk) {
        const int dOff = ot * 32 + blk * 8 + halfW * 4;
        uint2 gRaw = *reinterpret_cast<const uint2*>(gPtr + dOff);
        const __half2* gh = reinterpret_cast<const __half2*>(&gRaw);
        float2 g0 = __half22float2(gh[0]);
        float2 g1 = __half22float2(gh[1]);
        uint2 oRaw;
        oRaw.x = pack2Half((oAcc[r][ot][blk * 4 + 0] * invSum) / (1.f + exp2f(-g0.x * kLog2e)),
                           (oAcc[r][ot][blk * 4 + 1] * invSum) / (1.f + exp2f(-g0.y * kLog2e)));
        oRaw.y = pack2Half((oAcc[r][ot][blk * 4 + 2] * invSum) / (1.f + exp2f(-g1.x * kLog2e)),
                           (oAcc[r][ot][blk * 4 + 3] * invSum) / (1.f + exp2f(-g1.y * kLog2e)));
        *reinterpret_cast<uint2*>(oPtr + dOff) = oRaw;
      }
    }
  }
}

}  // namespace

const char* triAttnCandidateName() {
  return "native-mfma-32x32x16 (4w, RR=2, BK=64, ds_read_tr16, lazy-rescale)";
}

void triAttnCandidate(const TriAttnArgs& a) {
  if (a.n <= 0 || a.rows == 0 || a.heads <= 0) return;
  constexpr int WARPS = 4;
  constexpr int RR = 2;
  constexpr int BK = 64;
  constexpr int BQ = WARPS * 32;
  const int numQBlocks = (a.n + BQ - 1) / BQ;
  const int numRowGroups = ((int)a.rows + RR - 1) / RR;
  const int grid = numRowGroups * a.heads * numQBlocks;
  triAttnMfma32K<TRI_HEAD_DIM, WARPS, RR, BK><<<grid, WARPS * 64, 0, a.stream>>>(
      a.qkvg, a.bias, a.out, a.n, a.heads, a.biasStride, (int)a.rows, a.scale * kLog2e);
}
