// Triangle attention (tri_attn.h) on CDNA matrix cores in their own operand layouts: FlashAttention-2 with the scores
// computed transposed, so that each lane owns one query and no fragment is ever shuffled between lanes.
//
// v_mfma_f32_16x16x32_f16 (CDNA4 ISA, section 7.1.4): with p = lane & 15 and g = lane >> 4, a lane holds A[p][8g..8g+7]
// and B[8g..8g+7][p] as eight halves each, and D[4g..4g+3][p] as four floats. Three products, per 16 queries:
//
//   S^T = K Q^T     A = K (row p a key, d = 8g..8g+7: one 16-byte read of a K row), B = Q^T (column p a query, the
//                   same eight d of its Q row, kept in registers). Lane (p, g) gets S[query p][4g..4g+3] of the block.
//   O^T += V^T P^T  B = P^T (column p a query, eight keys), A = V^T (row p a d, the same eight keys: V is stored
//                   transposed in LDS so that this is one 16-byte read). O^T[4g..4g+3][query p] stays in the lane.
//
// The order of the k dimension is free as long as A and B agree, which lets the key order be chosen so that the
// eight keys lane (p, g) holds in a 32-key chunk are contiguous: MFMA row 4g + i of half b (b = 0, 1) of a chunk is
// key 8g + 4b + i. Then the P a lane computes is already its B operand for P V, the V^T operand is eight contiguous
// keys, and the bias a lane adds is one 16-byte load of its query's bias row. A query's scores are spread over the
// four lanes p, p + 16, p + 32, p + 48, so the running maximum takes two cross-lane steps a tile; the row sums are
// kept per lane and combined once at the end.
//
// A workgroup is one (grid row, head) and WAVES x QBLOCKS x 16 queries; its wavefronts share K and V tiles of KEYS
// keys staged through LDS, double-buffered with one barrier a tile, the next tile's loads in flight during the
// current tile's math. Scores and softmax statistics are f32, P is f16.
#include "tri_attn.h"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace {

typedef _Float16 half4 __attribute__((ext_vector_type(4)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef float float4v __attribute__((ext_vector_type(4)));

constexpr float LOG2E = 1.4426950408889634f;
constexpr int WAVE = 64;
constexpr int WAVES = 4;                          // a workgroup
constexpr int QBLOCKS = 2;                        // 16-query blocks a wavefront
constexpr int QUERIES = WAVES * QBLOCKS * 16;     // a workgroup
constexpr int CHUNKS = 2;                         // 32-key chunks a tile
constexpr int KEYS = CHUNKS * 32;                 // a tile
constexpr int THREADS = WAVES * WAVE;
constexpr int LDS_PAD = 8;                        // halves at the end of each LDS row, against bank conflicts

// c + A (16x32) B (32x16), operands in the layout above
__device__ __forceinline__ float4v mfma16x16x32(half8 a, half8 b, float4v c) {
#if defined(__gfx950__)
  return __builtin_amdgcn_mfma_f32_16x16x32_f16(a, b, c, 0, 0, 0);
#elif defined(__gfx90a__) || defined(__gfx942__)
  // two k = 16 steps (a lane holds k = 4g..4g+3 of each): the same sum over a different k order
  c = __builtin_amdgcn_mfma_f32_16x16x16f16(a.lo, b.lo, c, 0, 0, 0);
  return __builtin_amdgcn_mfma_f32_16x16x16f16(a.hi, b.hi, c, 0, 0, 0);
#elif defined(__HIP_DEVICE_COMPILE__)
#error "the triangle attention candidate needs CDNA matrix cores (gfx90a, gfx942 or gfx950)"
#else
  return c;   // host pass, never called
#endif
}

__device__ __forceinline__ half8 load8(const _Float16* p) { return *reinterpret_cast<const half8*>(p); }
__device__ __forceinline__ float maxAcrossGroups(float x) {
  x = fmaxf(x, __shfl_xor(x, 16));
  return fmaxf(x, __shfl_xor(x, 32));
}
__device__ __forceinline__ float sumAcrossGroups(float x) {
  x += __shfl_xor(x, 16);
  return x + __shfl_xor(x, 32);
}

template <int D>
struct Tile {
  _Float16 k[KEYS][D + LDS_PAD];    // k[key][d]
  _Float16 vt[D][KEYS + LDS_PAD];   // vt[d][key]
};

// One thread's share of a K and V tile in flight from global memory to LDS: (key, 8-wide d slice) pairs
template <int D>
struct TileLoad {
  static constexpr int SLICES = KEYS * D / 8, PER_THREAD = SLICES / THREADS;
  static_assert(SLICES % THREADS == 0, "a tile's K or V must split evenly over the workgroup");
  half8 k[PER_THREAD], v[PER_THREAD];

  // keys past n read as zeros: their scores are masked, but V must be finite for P = 0 to contribute nothing
  __device__ void load(const _Float16* kRow, const _Float16* vRow, int stride, int key0, int n) {
#pragma unroll
    for (int s = 0; s < PER_THREAD; ++s) {
      const int slice = threadIdx.x + s * THREADS, key = key0 + slice / (D / 8), d = slice % (D / 8) * 8;
      const half8 zero = {};
      k[s] = key < n ? load8(kRow + (size_t)key * stride + d) : zero;
      v[s] = key < n ? load8(vRow + (size_t)key * stride + d) : zero;
    }
  }
  __device__ void store(Tile<D>& t) const {
#pragma unroll
    for (int s = 0; s < PER_THREAD; ++s) {
      const int slice = threadIdx.x + s * THREADS, key = slice / (D / 8), d = slice % (D / 8) * 8;
      *reinterpret_cast<half8*>(&t.k[key][d]) = k[s];
#pragma unroll
      for (int i = 0; i < 8; ++i) t.vt[d + i][key] = v[s][i];
    }
  }
};

// One 16-query block of a wavefront: its Q operand, online softmax state and O^T accumulator
template <int D>
struct QueryBlock {
  half8 q[D / 32];
  float m = -INFINITY;   // running maximum of the query's scores (log2 units), the same in the query's four lanes
  float l = 0.f;         // this lane's share of the sum of exp2(score - m)
  float4v o[D / 16] = {};
};

// Scores of one tile for one query block, in log2 units: s[c][j] is key 32c + 8g + j. TAIL masks keys >= n.
template <int D, bool TAIL>
__device__ __forceinline__ void tileScores(const Tile<D>& t, const QueryBlock<D>& qb, const half8 (&bias)[CHUNKS],
                                           float qkScale, int key0, int n, float (&s)[CHUNKS][8]) {
  const int p = threadIdx.x & 15, g = (threadIdx.x >> 4) & 3;
#pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const int key = 32 * c + 8 * (p >> 2) + 4 * b + (p & 3);   // the key of MFMA row p
      float4v acc = {};
#pragma unroll
      for (int kd = 0; kd < D / 32; ++kd) acc = mfma16x16x32(load8(&t.k[key][32 * kd + 8 * g]), qb.q[kd], acc);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = 4 * b + i;
        s[c][j] = fmaf(acc[i], qkScale, (float)bias[c][j]);
        if (TAIL && key0 + 32 * c + 8 * g + j >= n) s[c][j] = -INFINITY;
      }
    }
  }
}

// The online softmax update and O^T += V^T P^T for one tile and query block
template <int D>
__device__ __forceinline__ void tileAccumulate(const Tile<D>& t, QueryBlock<D>& qb, const float (&s)[CHUNKS][8]) {
  const int p = threadIdx.x & 15, g = (threadIdx.x >> 4) & 3;
  float mTile = s[0][0];
#pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {
#pragma unroll
    for (int j = 0; j < 8; ++j) mTile = fmaxf(mTile, s[c][j]);
  }
  // finite after the first tile, which always holds key 0
  const float mNew = fmaxf(qb.m, maxAcrossGroups(mTile));
  const float alpha = __builtin_amdgcn_exp2f(qb.m - mNew);
  qb.m = mNew;
  qb.l *= alpha;
#pragma unroll
  for (int db = 0; db < D / 16; ++db) qb.o[db] *= alpha;
#pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {
    half8 pt;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float e = __builtin_amdgcn_exp2f(s[c][j] - mNew);
      qb.l += e;
      pt[j] = (_Float16)e;
    }
#pragma unroll
    for (int db = 0; db < D / 16; ++db)
      qb.o[db] = mfma16x16x32(load8(&t.vt[16 * db + p][32 * c + 8 * g]), pt, qb.o[db]);
  }
}

// bias[c] = bias[query][key0 + 32c + 8g ..+ 7]. A slice starting at or past n is not loaded (the scores mask it); one
// starting before n lies within the row's biasStride, a multiple of 8.
__device__ __forceinline__ void loadBias(const _Float16* biasRow, int key0, int n, half8 (&bias)[CHUNKS]) {
  const int g = (threadIdx.x >> 4) & 3;
#pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {
    const int key = key0 + 32 * c + 8 * g;
    const half8 zero = {};
    bias[c] = key < n ? load8(biasRow + key) : zero;
  }
}

template <int D>
__global__ void __launch_bounds__(THREADS) triAttnK(const _Float16* __restrict__ qkvg, const _Float16* __restrict__ bias,
                                                    int biasStride, _Float16* __restrict__ out, int n, int heads,
                                                    int rows, float qkScale) {
  __shared__ Tile<D> tiles[2];
  const int W = heads * D, stride = 4 * W;
  // grid rows vary fastest, so that the workgroups running at once share their heads' bias tiles in the caches
  const int row = blockIdx.x % rows, h = blockIdx.x / rows % heads, qTile = blockIdx.x / rows / heads;
  const int wave = threadIdx.x / WAVE, p = threadIdx.x & 15, g = (threadIdx.x >> 4) & 3;
  const _Float16* rowBase = qkvg + (size_t)row * n * stride + h * D;

  QueryBlock<D> qbs[QBLOCKS];
  const _Float16* biasRows[QBLOCKS];
  int queries[QBLOCKS];
#pragma unroll
  for (int b = 0; b < QBLOCKS; ++b) {
    queries[b] = qTile * QUERIES + (wave * QBLOCKS + b) * 16 + p;
    const int qClamped = min(queries[b], n - 1);   // a query past n computes a copy of the last and is not stored
#pragma unroll
    for (int kd = 0; kd < D / 32; ++kd) qbs[b].q[kd] = load8(rowBase + (size_t)qClamped * stride + 32 * kd + 8 * g);
    biasRows[b] = bias + ((size_t)h * n + qClamped) * biasStride;
  }

  const int tilesN = (n + KEYS - 1) / KEYS;
  TileLoad<D> next;
  next.load(rowBase + W, rowBase + 2 * W, stride, 0, n);
  next.store(tiles[0]);
  half8 biasNext[QBLOCKS][CHUNKS];
#pragma unroll
  for (int b = 0; b < QBLOCKS; ++b) loadBias(biasRows[b], 0, n, biasNext[b]);
  __syncthreads();

  for (int ti = 0; ti < tilesN; ++ti) {
    const int key0 = ti * KEYS;
    const bool more = ti + 1 < tilesN;
    half8 biasCur[QBLOCKS][CHUNKS];
#pragma unroll
    for (int b = 0; b < QBLOCKS; ++b) {
#pragma unroll
      for (int c = 0; c < CHUNKS; ++c) biasCur[b][c] = biasNext[b][c];
    }
    if (more) {
      next.load(rowBase + W, rowBase + 2 * W, stride, key0 + KEYS, n);
#pragma unroll
      for (int b = 0; b < QBLOCKS; ++b) loadBias(biasRows[b], key0 + KEYS, n, biasNext[b]);
    }
    const Tile<D>& t = tiles[ti & 1];
#pragma unroll
    for (int b = 0; b < QBLOCKS; ++b) {
      float s[CHUNKS][8];
      if (key0 + KEYS <= n) tileScores<D, false>(t, qbs[b], biasCur[b], qkScale, key0, n, s);
      else tileScores<D, true>(t, qbs[b], biasCur[b], qkScale, key0, n, s);
      tileAccumulate<D>(t, qbs[b], s);
    }
    // the other buffer was last read in the previous tile, before the barrier that ended it
    if (more) next.store(tiles[(ti + 1) & 1]);
    __syncthreads();
  }

  // lane (p, g) holds O^T[16 db + 4g + i][query p]
#pragma unroll
  for (int b = 0; b < QBLOCKS; ++b) {
    if (queries[b] >= n) continue;
    const float invL = 1.f / sumAcrossGroups(qbs[b].l);
    const size_t pos = (size_t)row * n + queries[b];
    const _Float16* gate = qkvg + pos * stride + 3 * W + h * D;
    _Float16* o = out + pos * W + h * D;
#pragma unroll
    for (int db = 0; db < D / 16; ++db) {
      const int d = 16 * db + 4 * g;
      const half4 gl = *reinterpret_cast<const half4*>(gate + d);
      half4 r;
#pragma unroll
      for (int i = 0; i < 4; ++i) r[i] = (_Float16)(qbs[b].o[db][i] * invL / (1.f + __expf(-(float)gl[i])));
      *reinterpret_cast<half4*>(o + d) = r;
    }
  }
}

}  // namespace

void triAttnCandidate(const TriAttnArgs& a) {
  if (a.n <= 0 || a.rows == 0) return;
  const size_t blocks = a.rows * a.heads * ((a.n + QUERIES - 1) / QUERIES);
  if (blocks > 0x7fffffff) {
    fprintf(stderr, "triAttnCandidate: %zu workgroups is too many for one launch\n", blocks);
    exit(1);
  }
  triAttnK<TRI_HEAD_DIM><<<(unsigned)blocks, THREADS, 0, a.stream>>>(
      reinterpret_cast<const _Float16*>(a.qkvg), reinterpret_cast<const _Float16*>(a.bias), a.biasStride,
      reinterpret_cast<_Float16*>(a.out), a.n, a.heads, (int)a.rows, a.scale * LOG2E);
}

const char* triAttnCandidateName() { return "native MFMA layouts, transposed scores (S^T = K Q^T)"; }
