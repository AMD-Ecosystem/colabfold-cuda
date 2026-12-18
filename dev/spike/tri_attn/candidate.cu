// Native CDNA4 (gfx950) MFMA triangle attention kernel.
//
// Computes S^T = K * Q^T and O^T = V^T * P^T using v_mfma_f32_16x16x32_f16 directly
// in native wavefront-64 register layouts (zero cross-lane fragment shuffles).
//
// Layout invariants for a 64-lane wavefront (p = lane & 15, g = lane >> 4 in 0..3):
//   Q^T (32 x 16, operand B of S^T): lane (p, g) holds Q[query=p, d=8*g..8*g+7].
//   K0  (16 x 32, operand A of S^T): row r holds key (r & ~3)*2 + (r & 3)     (keys 0..3, 8..11, 16..19, 24..27).
//   K1  (16 x 32, operand A of S^T): row r holds key (r & ~3)*2 + 4 + (r & 3) (keys 4..7, 12..15, 20..23, 28..31).
//   S0  (16 x 16, output of K0*Q^T): lane (p, g) holds S[query=p, key=8*g + 0..3].
//   S1  (16 x 16, output of K1*Q^T): lane (p, g) holds S[query=p, key=8*g + 4..7].
//
// Interleaving K0 and K1 in groups of 4 keys makes every lane's 8 keys contiguous:
//   - bias[h][query=p][j0 + 8*g .. +7] is one 128-bit aligned vector load per lane.
//   - Softmax max reduction across the 4 key groups of query p uses two v_permlane*_swap_b32 ops.
//   - Row-sum l stays unreduced per key group until the epilogue (one reduction total).
//   - Concatenating f16(P0[0..3]) and f16(P1[0..3]) directly forms operand B of O^T = V^T * P^T.
//   - O^T outputs O[query=p, d=4*g..4*g+3] (and +16) on the exact lanes holding rowMax/rowSum for query p.

#include "tri_attn.h"
#include <cmath>
#include <cstdint>

namespace {

constexpr float kLog2E = 1.4426950408889634f;

using Half4 = _Float16 __attribute__((ext_vector_type(4)));
using Half8 = _Float16 __attribute__((ext_vector_type(8)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Uint2 = unsigned int __attribute__((ext_vector_type(2)));

__device__ __forceinline__ Float4 mfma16x16x32F16(Half8 a, Half8 b, Float4 c) {
#if defined(__gfx950__)
  return __builtin_amdgcn_mfma_f32_16x16x32_f16(a, b, c, 0, 0, 0);
#else
  Half4 a0 = {a[0], a[1], a[2], a[3]};
  Half4 a1 = {a[4], a[5], a[6], a[7]};
  Half4 b0 = {b[0], b[1], b[2], b[3]};
  Half4 b1 = {b[4], b[5], b[6], b[7]};
  c = __builtin_amdgcn_mfma_f32_16x16x16f16(a0, b0, c, 0, 0, 0);
  return __builtin_amdgcn_mfma_f32_16x16x16f16(a1, b1, c, 0, 0, 0);
#endif
}

__device__ __forceinline__ float swap16Max(float x) {
#if defined(__gfx950__) || defined(__gfx942__)
  Uint2 s = __builtin_amdgcn_permlane16_swap(__float_as_uint(x), __float_as_uint(x), false, false);
  return fmaxf(__uint_as_float(s[0]), __uint_as_float(s[1]));
#else
  int peer = __lane_id() ^ 16;
  float y = __uint_as_float(__builtin_amdgcn_ds_bpermute(peer << 2, __float_as_int(x)));
  return fmaxf(x, y);
#endif
}

__device__ __forceinline__ float swap32Max(float x) {
#if defined(__gfx950__) || defined(__gfx942__)
  Uint2 s = __builtin_amdgcn_permlane32_swap(__float_as_uint(x), __float_as_uint(x), false, false);
  return fmaxf(__uint_as_float(s[0]), __uint_as_float(s[1]));
#else
  int peer = __lane_id() ^ 32;
  float y = __uint_as_float(__builtin_amdgcn_ds_bpermute(peer << 2, __float_as_int(x)));
  return fmaxf(x, y);
#endif
}

__device__ __forceinline__ float waveReduce4Max(float x) {
  return swap32Max(swap16Max(x));
}

__device__ __forceinline__ float waveReduce4Sum(float x) {
#if defined(__gfx950__) || defined(__gfx942__)
  Uint2 s16 = __builtin_amdgcn_permlane16_swap(__float_as_uint(x), __float_as_uint(x), false, false);
  float a = __uint_as_float(s16[0]) + __uint_as_float(s16[1]);
  Uint2 s32 = __builtin_amdgcn_permlane32_swap(__float_as_uint(a), __float_as_uint(a), false, false);
  return __uint_as_float(s32[0]) + __uint_as_float(s32[1]);
#else
  int lane = __lane_id();
  x += __uint_as_float(__builtin_amdgcn_ds_bpermute((lane ^ 16) << 2, __float_as_int(x)));
  x += __uint_as_float(__builtin_amdgcn_ds_bpermute((lane ^ 32) << 2, __float_as_int(x)));
  return x;
#endif
}

__device__ __forceinline__ Half8 loadHalf8(const __half* ptr) {
  union {
    uint4 u;
    Half8 h;
  } v;
  v.u = *reinterpret_cast<const uint4*>(ptr);
  return v.h;
}

__device__ __forceinline__ Half8 packP(const float p0[4], const float p1[4]) {
  union {
    uint32_t u[4];
    Half8 h;
  } out;
  __half2 h0 = __floats2half2_rn(p0[0], p0[1]);
  __half2 h1 = __floats2half2_rn(p0[2], p0[3]);
  __half2 h2 = __floats2half2_rn(p1[0], p1[1]);
  __half2 h3 = __floats2half2_rn(p1[2], p1[3]);
  out.u[0] = *reinterpret_cast<uint32_t*>(&h0);
  out.u[1] = *reinterpret_cast<uint32_t*>(&h1);
  out.u[2] = *reinterpret_cast<uint32_t*>(&h2);
  out.u[3] = *reinterpret_cast<uint32_t*>(&h3);
  return out.h;
}

// Swizzle 16-byte chunk index c in 0..3 by key row r: conflict-free on 64-bank CDNA4 LDS.
__device__ __forceinline__ int swizzleKChunk(int r, int c) {
  return c ^ ((r >> 3) & 3);
}

template <int D, int WARPS, int MT, int BK>
__global__ void __launch_bounds__(WARPS * 64, 4)
triAttnMfmaK(const __half* __restrict__ qkvg,
             const __half* __restrict__ bias,
             int biasStride,
             __half* __restrict__ out,
             int n,
             int heads,
             size_t rows,
             float scaleLog2e,
             int nqt,
             int swRows) {
  static_assert(D == 32, "D == 32 specialized");
  static_assert(BK % 32 == 0, "BK must be a multiple of 32");
  constexpr int kThreads = WARPS * 64;
  constexpr int kBQ = WARPS * MT * 16;
  constexpr int kLdv = BK + 8;  // 16-byte aligned, bank-conflict-free on 64-bank LDS
  constexpr int kKVChunks = BK * (D / 8);
  constexpr int kKVPer = (kKVChunks + kThreads - 1) / kThreads;

  // Map linearized block index to (h, row, qt) with row-group swizzling so
  // concurrent workgroups share bias[h][qt] in L2 while keeping K/V locality.
  const size_t bid = blockIdx.x;
  const size_t perHead = rows * (size_t)nqt;
  const int h = (int)(bid / perHead);
  const size_t rem = bid % perHead;
  size_t r;
  int qt;
  if (swRows > 1) {
    const size_t grpSize = (size_t)swRows * (size_t)nqt;
    const size_t grp = rem / grpSize;
    const size_t within = rem % grpSize;
    const size_t r0 = grp * (size_t)swRows;
    const size_t rSpan = (r0 + (size_t)swRows <= rows) ? (size_t)swRows : (rows - r0);
    r = r0 + within % rSpan;
    qt = (int)(within / rSpan);
  } else {
    r = rem / (size_t)nqt;
    qt = (int)(rem % (size_t)nqt);
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 6;
  const int lane = tid & 63;
  const int p = lane & 15;
  const int g = lane >> 4;

  const size_t W = (size_t)heads * D;
  const size_t posStride = 4 * W;
  const size_t rowStride = (size_t)n * posStride;
  const __half* rowBase = qkvg + r * rowStride + (size_t)h * D;
  const __half* kBase = rowBase + W;
  const __half* vBase = rowBase + 2 * W;
  const __half* gBase = rowBase + 3 * W;
  const __half* biasHead = bias + (size_t)h * (size_t)n * (size_t)biasStride;

  __shared__ __align__(16) __half smemK[2][BK][D];
  __shared__ __align__(16) __half smemVt[2][D][kLdv];

  // Load Q fragments into registers once for the entire key loop.
  // Out-of-bounds query lanes clamp biasRowPtr to row 0 (never written in epilogue)
  // so interior bias loads are completely branchless.
  const int qBase = qt * kBQ + warp * MT * 16;
  Half8 qFrag[MT];
  int qi[MT];
  const __half* biasRowPtr[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    qi[m] = qBase + m * 16 + p;
    if (qi[m] < n) {
      qFrag[m] = loadHalf8(rowBase + (size_t)qi[m] * posStride + g * 8);
      biasRowPtr[m] = biasHead + (size_t)qi[m] * (size_t)biasStride + g * 8;
    } else {
      qFrag[m] = {0, 0, 0, 0, 0, 0, 0, 0};
      biasRowPtr[m] = biasHead + g * 8;
    }
  }

  // Precompute global load coordinates for K and V.
  uint4 regK[kKVPer], regV[kKVPer];
  int loadJ[kKVPer], loadC[kKVPer];
#pragma unroll
  for (int idx = 0; idx < kKVPer; ++idx) {
    const int u = idx * kThreads + tid;
    loadJ[idx] = u / (D / 8);
    loadC[idx] = u % (D / 8);
  }

  auto loadKVFull = [&](int j0) {
#pragma unroll
    for (int idx = 0; idx < kKVPer; ++idx) {
      if (kKVChunks % kThreads != 0 && idx * kThreads + tid >= kKVChunks) continue;
      const size_t off = (size_t)(j0 + loadJ[idx]) * posStride + loadC[idx] * 8;
      regK[idx] = *reinterpret_cast<const uint4*>(kBase + off);
      regV[idx] = *reinterpret_cast<const uint4*>(vBase + off);
    }
  };

  auto loadKVTail = [&](int j0) {
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int idx = 0; idx < kKVPer; ++idx) {
      if (kKVChunks % kThreads != 0 && idx * kThreads + tid >= kKVChunks) continue;
      const int j = j0 + loadJ[idx];
      if (j < n) {
        const size_t off = (size_t)j * posStride + loadC[idx] * 8;
        regK[idx] = *reinterpret_cast<const uint4*>(kBase + off);
        regV[idx] = *reinterpret_cast<const uint4*>(vBase + off);
      } else {
        regK[idx] = zero4;
        regV[idx] = zero4;
      }
    }
  };

  auto storeKVSmem = [&](int st) {
#pragma unroll
    for (int idx = 0; idx < kKVPer; ++idx) {
      if (kKVChunks % kThreads != 0 && idx * kThreads + tid >= kKVChunks) continue;
      const int j = loadJ[idx];
      const int c = loadC[idx];
      const int sc = swizzleKChunk(j, c);
      *reinterpret_cast<uint4*>(&smemK[st][j][sc * 8]) = regK[idx];

      union {
        uint4 u;
        __half h[8];
      } vu;
      vu.u = regV[idx];
      const int d0 = c * 8;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        smemVt[st][d0 + e][j] = vu.h[e];
      }
    }
  };

  // Interleaved K0/K1 row indices (groups of 4 keys) for zero-shuffle bias and P^T alignment.
  const int kRow0 = (p & ~3) * 2 + (p & 3);
  const int kRow1 = kRow0 + 4;
  const int kSwiz0 = swizzleKChunk(kRow0, g) * 8;
  const int kSwiz1 = swizzleKChunk(kRow1, g) * 8;

  Float4 accLo[MT], accHi[MT];
  float rowMax[MT], rowSum[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    accLo[m] = {0.f, 0.f, 0.f, 0.f};
    accHi[m] = {0.f, 0.f, 0.f, 0.f};
    rowMax[m] = -INFINITY;
    rowSum[m] = 0.f;
  }

  auto computeSubTile = [&](int st, int ks, int jSub, bool isFirst, bool isTail,
                            const uint4 biasU[MT]) {
    const int kOff = ks * 32;
    const Half8 k0 = loadHalf8(&smemK[st][kOff + kRow0][kSwiz0]);
    const Half8 k1 = loadHalf8(&smemK[st][kOff + kRow1][kSwiz1]);
    const Half8 vtLo = loadHalf8(&smemVt[st][p][kOff + g * 8]);
    const Half8 vtHi = loadHalf8(&smemVt[st][16 + p][kOff + g * 8]);

    // Issue all Q*K^T MFMAs for this 32-key sub-tile together before softmax.
    Float4 s0[MT], s1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      Float4 z = {0.f, 0.f, 0.f, 0.f};
      s0[m] = mfma16x16x32F16(k0, qFrag[m], z);
      s1[m] = mfma16x16x32F16(k1, qFrag[m], z);
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
      union {
        uint4 u;
        __half2 h2[4];
      } bv;
      bv.u = biasU[m];

      const float2 b0 = __half22float2(bv.h2[0]);
      const float2 b1 = __half22float2(bv.h2[1]);
      const float2 b2 = __half22float2(bv.h2[2]);
      const float2 b3 = __half22float2(bv.h2[3]);

      float sc0[4] = {
        fmaf(s0[m][0], scaleLog2e, b0.x),
        fmaf(s0[m][1], scaleLog2e, b0.y),
        fmaf(s0[m][2], scaleLog2e, b1.x),
        fmaf(s0[m][3], scaleLog2e, b1.y),
      };
      float sc1[4] = {
        fmaf(s1[m][0], scaleLog2e, b2.x),
        fmaf(s1[m][1], scaleLog2e, b2.y),
        fmaf(s1[m][2], scaleLog2e, b3.x),
        fmaf(s1[m][3], scaleLog2e, b3.y),
      };

      if (isTail) {
        const int keyBase = jSub + g * 8;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          if (keyBase + e >= n) sc0[e] = -INFINITY;
          if (keyBase + 4 + e >= n) sc1[e] = -INFINITY;
        }
      }

      float mLocal = fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3]));
      mLocal = fmaxf(mLocal, fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3])));
      const float mTile = waveReduce4Max(mLocal);

      if (isFirst) {
        rowMax[m] = mTile;
      } else {
        const float mNew = fmaxf(rowMax[m], mTile);
        const float alpha = exp2f(rowMax[m] - mNew);
        rowMax[m] = mNew;
        rowSum[m] *= alpha;
        accLo[m] *= alpha;
        accHi[m] *= alpha;
      }

      const float rm = rowMax[m];
      float p0[4] = {
        exp2f(sc0[0] - rm),
        exp2f(sc0[1] - rm),
        exp2f(sc0[2] - rm),
        exp2f(sc0[3] - rm),
      };
      float p1[4] = {
        exp2f(sc1[0] - rm),
        exp2f(sc1[1] - rm),
        exp2f(sc1[2] - rm),
        exp2f(sc1[3] - rm),
      };

      rowSum[m] += (p0[0] + p0[1]) + (p0[2] + p0[3]) + (p1[0] + p1[1]) + (p1[2] + p1[3]);

      const Half8 pFrag = packP(p0, p1);
      accLo[m] = mfma16x16x32F16(vtLo, pFrag, accLo[m]);
      accHi[m] = mfma16x16x32F16(vtHi, pFrag, accHi[m]);
    }
  };

  const int fullTiles = n / BK;
  const bool hasTail = (n % BK) != 0;
  const int numTiles = fullTiles + (hasTail ? 1 : 0);

  // Load tile 0 into stage 0.
  if (fullTiles > 0) {
    loadKVFull(0);
  } else {
    loadKVTail(0);
  }
  storeKVSmem(0);
  __syncthreads();

  // Interior full tiles: branchless bias loads, no key-bound masking.
  for (int t = 0; t < fullTiles; ++t) {
    const int st = t & 1;
    const int j0 = t * BK;

    // Issue bias loads for ks=0 before compute; issue ks=1 bias loads and then
    // next-tile K/V prefetch so vmcnt waits only on bias while K/V stays in flight.
    uint4 b0[MT], b1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      b0[m] = *reinterpret_cast<const uint4*>(biasRowPtr[m] + j0);
    }
    computeSubTile(st, 0, j0, t == 0, false, b0);

#pragma unroll
    for (int m = 0; m < MT; ++m) {
      b1[m] = *reinterpret_cast<const uint4*>(biasRowPtr[m] + j0 + 32);
    }
    if (t + 1 < fullTiles) {
      loadKVFull(j0 + BK);
    } else if (hasTail) {
      loadKVTail(j0 + BK);
    }
    computeSubTile(st, 1, j0 + 32, false, false, b1);

    if (t + 1 < numTiles) {
      storeKVSmem((t + 1) & 1);
      __syncthreads();
    }
  }

  // Optional single tail tile (j0 = fullTiles * BK, 1..BK-1 valid keys).
  if (hasTail) {
    const int t = fullTiles;
    const int st = t & 1;
    const int j0 = t * BK;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int ks = 0; ks < BK / 32; ++ks) {
      const int jSub = j0 + ks * 32;
      if (jSub >= n) break;
      uint4 bTail[MT];
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        bTail[m] = (jSub + g * 8 < biasStride)
                       ? *reinterpret_cast<const uint4*>(biasRowPtr[m] + jSub)
                       : zero4;
      }
      computeSubTile(st, ks, jSub, (t == 0 && ks == 0), true, bTail);
    }
  }

  // Epilogue: finalize row sum across the 4 key groups, apply sigmoid gate, store f16 output.
  __half* outRowBase = out + r * (size_t)n * W + (size_t)h * D;
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const float lTotal = waveReduce4Sum(rowSum[m]);
    if (qi[m] < n) {
      const float invL = 1.0f / lTotal;
      const __half* gp = gBase + (size_t)qi[m] * posStride;
      union {
        uint2 u;
        __half2 h2[2];
      } gl, gh, ol, oh;
      gl.u = *reinterpret_cast<const uint2*>(gp + g * 4);
      gh.u = *reinterpret_cast<const uint2*>(gp + 16 + g * 4);

      const float2 gl0 = __half22float2(gl.h2[0]);
      const float2 gl1 = __half22float2(gl.h2[1]);
      const float2 gh0 = __half22float2(gh.h2[0]);
      const float2 gh1 = __half22float2(gh.h2[1]);

      auto gated = [&](float o, float gv) {
        return (o * invL) / (1.0f + exp2f(-gv * kLog2E));
      };

      ol.h2[0] = __floats2half2_rn(gated(accLo[m][0], gl0.x), gated(accLo[m][1], gl0.y));
      ol.h2[1] = __floats2half2_rn(gated(accLo[m][2], gl1.x), gated(accLo[m][3], gl1.y));
      oh.h2[0] = __floats2half2_rn(gated(accHi[m][0], gh0.x), gated(accHi[m][1], gh0.y));
      oh.h2[1] = __floats2half2_rn(gated(accHi[m][2], gh1.x), gated(accHi[m][3], gh1.y));

      __half* op = outRowBase + (size_t)qi[m] * W;
      *reinterpret_cast<uint2*>(op + g * 4) = ol.u;
      *reinterpret_cast<uint2*>(op + 16 + g * 4) = oh.u;
    }
  }
}

}  // namespace

void triAttnCandidate(const TriAttnArgs& args) {
  if (args.n <= 0 || args.rows == 0 || args.heads <= 0) return;
  constexpr int kWarps = 4;
  constexpr int kMT = 2;
  constexpr int kBK = 64;
  constexpr int kBQ = kWarps * kMT * 16;

  const int nqt = (args.n + kBQ - 1) / kBQ;
  const size_t totalBlocks = (size_t)args.heads * args.rows * (size_t)nqt;
  const float scaleLog2e = args.scale * kLog2E;
  const int swRows = (args.n >= 2048) ? 16 : 4;

  triAttnMfmaK<TRI_HEAD_DIM, kWarps, kMT, kBK>
      <<<dim3((unsigned)totalBlocks), kWarps * 64, 0, args.stream>>>(
          args.qkvg, args.bias, args.biasStride, args.out,
          args.n, args.heads, args.rows, scaleLog2e, nqt, swRows);
}

const char* triAttnCandidateName() {
  return "native-mfma-16x16x32 (4w, MT=2, BK=64, direct-bias)";
}
