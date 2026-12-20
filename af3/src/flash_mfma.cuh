// The unmasked 32-wide grid attention (the triangle attention) on CDNA4's matrix cores in
// their own operand layouts (MI350 series, gfx950): flashGrid2R's contract - qkvg [row][pos][4W] f16 with the gate bias
// added, the bias [head][query][stride] f16 already times log2 e, out [row][pos][W] f16 - as FlashAttention-2 with the
// scores computed transposed, so that each lane owns one query and no fragment is ever shuffled between lanes.
// Elsewhere flashGrid2R runs on the mma.sync fragment layouts (mfma.cuh), whose gathers cost most of its time: on an
// MI355X this kernel takes 10.9% / 10.0% of its time at 1,208 / 4,967 tokens (cf-af3's chunks of 434 / 256 rows).
//
// v_mfma_f32_16x16x32_f16 (CDNA4 ISA, section 7.1.4): with p = lane & 15 and g = lane >> 4, a lane holds A[p][8g..8g+7]
// and B[8g..8g+7][p] as eight halves each, and D[4g..4g+3][p] as four floats. Per 16 queries and 32-key chunk:
//
//   S^T = s K Q^T + E B - m A = K (row p a key, d = 8g..8g+7: one 16-byte LDS read), B = Q^T (column p a query, the
//                           same eight d of its Q row, held in registers); s = scale log2 e, applied to the f32 product.
//                           The bias and the shift m come in through a second MFMA's accumulator, see biasSelector.
//                           Lane (p, g) gets S[query p][4 keys].
//   O^T += V^T P^T          B = P^T (column p a query, eight keys), A = V^T (row p a d, the same eight keys: V is
//                           stored transposed in LDS so that this is one 16-byte read). O^T[4g..4g+3][query p] stays
//                           in the lane.
//   L += 1 P^T              the softmax denominators, A all ones: every row of L is the column sums of P^T, so each
//                           lane gets its query's sum over the keys, from the same f16 P as the numerator.
//
// The order of the k dimension is free as long as A and B agree, which lets the key order be chosen so that the
// eight keys lane (p, g) holds in a chunk are contiguous: MFMA row 4g + i of half b (b = 0, 1) of a chunk is key
// 8g + 4b + i. Then the P a lane computes is already its B operand for P V, the V^T operand is eight contiguous keys,
// and the bias a lane needs is one 16-byte load of its query's bias row. A query's scores are spread over the four
// lanes p, p + 16, p + 32, p + 48, so a tile's maximum takes two cross-lane steps.
//
// A workgroup is one (grid row, head) and WAVES x QBLOCKS x 16 queries; its wavefronts share K and V tiles of
// CHUNKS x 32 keys staged through LDS, double-buffered with one barrier a tile, the next tile's loads in flight during
// the current tile's math. Scores and softmax statistics are f32, P is f16. Every score must be finite (no mask, a
// finite bias): the bias selector multiplies the other keys' bias by 0.
//
// The same kernel runs the diffusion transformer's token attention (tokenRun): head width 48, the query bias added to
// Q before its rounding to f16, the samples as grid rows sharing one bias. A 48-wide head is a k = 32 product over
// d 0..31 and a k = 16 one over d 32..47 (lane (p, g) holding d 32 + 4g ..+ 3), into the same accumulator. On gfx942
// and gfx90a, which have no k = 32 instruction, each k = 32 product would be two k = 16 ones; tokenRun is built for
// gfx950 only until it has run on those.
#pragma once
#if defined(__HIP__)
#include <climits>

namespace mfmaa {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
#define LF_MFMAA 1
#else
#define LF_MFMAA 0
#endif

typedef _Float16 half4v __attribute__((ext_vector_type(4)));
typedef _Float16 half8v __attribute__((ext_vector_type(8)));
typedef float float4v __attribute__((ext_vector_type(4)));

constexpr int WAVE = 64;
constexpr int LDS_PAD = 8;   // halves at the end of each LDS row: 16-byte aligned rows that start on different banks
constexpr int XCDS = 8;      // MI355X: workgroups are dispatched to the dies round-robin
// A query's scores are shifted by m and only re-shifted when a tile's maximum exceeds m by more than this (log2
// units): P = exp2(score - m) stays at most 2^RESCALE_AT, well within f16, and most tiles skip the rescaling.
constexpr float RESCALE_AT = 8.f;

template <int D_, int WAVES_, int QBLOCKS_, int CHUNKS_, int QTILE_GROUP_>
struct Config {
  static constexpr int D = D_;
  static constexpr int WAVES = WAVES_;               // a workgroup
  static constexpr int QBLOCKS = QBLOCKS_;           // 16-query blocks a wavefront
  static constexpr int CHUNKS = CHUNKS_;             // 32-key chunks a tile
  static constexpr int QTILE_GROUP = QTILE_GROUP_;   // see workgroupTask
  static constexpr int QUERIES = WAVES * QBLOCKS * 16, KEYS = CHUNKS * 32, THREADS = WAVES * WAVE;
  static_assert(D % 16 == 0, "the head dim must be a multiple of the MFMA's k (32, or 16 for the last slice)");
  static_assert((CHUNKS & (CHUNKS - 1)) == 0, "the V^T swizzle needs a power-of-two tile");
};
// Measured on an MI355X against the alternatives: 8 x 1 queries (more wavefronts, less reuse of each K and V read),
// 64-key tiles at 2 x 2 (the registers cost occupancy), query-tile groups of 4 and 16 (no difference).
using GridConfig = Config<32, 4, 2, 2, 8>;
// The token attention (head width 48). Measured on an MI355X at 1,208 / 4,967 tokens and 5 rows, in % of this one's
// time: 4 x 2 queries 103 / 105, 4 x 1 95 / 123, 8 x 1 105 / 108, 32-key tiles 119 / 113, 128-key tiles 143 / 116,
// query-tile groups of 8 or 32 99-100 / 106-109.
using TokenConfig = Config<48, 8, 2, 2, 1>;
// The template stack's triangle attention (head width 16). Measured on an MI355X at 1,208 / 4,967 tokens (434 / 256
// rows), in % of this one's time: 4 x 4 queries 98 / 99, 8 x 2 108 / 108, 128-key tiles 106 / 103, 8 x 2 with 128-key
// tiles 109 / 104, 4 x 4 with 128-key tiles 134 / 124, query-tile groups of 1 (8 x 2) 108 / 114, 32-key tiles 112 / 122.
using TemplateConfig = Config<16, 4, 2, 2, 8>;

// c + A (16x16) B (16x16): lane (p, g) holds A[p][4g..4g+3] and B[4g..4g+3][p], D as for the k = 32 form.
// On gfx950 it is the k = 32 instruction with the lane's last four k slots zero, so that an accumulator chain never
// switches between the two instructions: two different MFMAs sharing an accumulator need wait states between them
// that LLVM did not insert before llvm/llvm-project#218363 (the compilers of ROCm 10.1 and 10.2 among them), and the
// x16 product on an x32 one's result, or the reverse, then gave wrong sums on an MI355X. Both are 4 passes, so the
// padded form costs nothing.
__device__ __forceinline__ float4v mfma16x16x16(half4v a, half4v b, float4v c) {
#if LF_MFMAA
  const half4v z = {};
  return __builtin_amdgcn_mfma_f32_16x16x32_f16(__builtin_shufflevector(a, z, 0, 1, 2, 3, 4, 5, 6, 7),
                                                __builtin_shufflevector(b, z, 0, 1, 2, 3, 4, 5, 6, 7), c, 0, 0, 0);
#elif LF_MFMA
  return __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, c, 0, 0, 0);
#else
  return c;
#endif
}
// c + A (16x32) B (32x16), operands in the layout above. CDNA2 and CDNA3 (gfx90a, gfx942) have no k = 32 form: two
// k = 16 products over the lane's first and last four k slots give the same sum, since only A and B have to agree on
// the order of k.
__device__ __forceinline__ float4v mfma16x16x32(half8v a, half8v b, float4v c) {
#if LF_MFMAA
  return __builtin_amdgcn_mfma_f32_16x16x32_f16(a, b, c, 0, 0, 0);
#else
  return mfma16x16x16(__builtin_shufflevector(a, a, 4, 5, 6, 7), __builtin_shufflevector(b, b, 4, 5, 6, 7),
                      mfma16x16x16(__builtin_shufflevector(a, a, 0, 1, 2, 3), __builtin_shufflevector(b, b, 0, 1, 2, 3), c));
#endif
}

__device__ __forceinline__ half8v load8(const _Float16* p) { return *reinterpret_cast<const half8v*>(p); }
__device__ __forceinline__ half4v load4(const _Float16* p) { return *reinterpret_cast<const half4v*>(p); }
__device__ __forceinline__ float maxAcrossGroups(float x) {
  x = fmaxf(x, __shfl_xor(x, 16));
  return fmaxf(x, __shfl_xor(x, 32));
}

struct Task {
  int row, h, qTile;
};
// The (grid row, head, query tile) of workgroup id. Each die takes a contiguous range of tasks, in which groups of
// QTILE_GROUP query tiles run over every row: the workgroups in flight on one die read a few rows' K and V and a few
// query tiles' bias, so each of those comes into that die's L2 once and is reused from there.
template <class C>
__device__ Task workgroupTask(int id, int count, int rows, int qTiles) {
  const int per = count / XCDS, extra = count % XCDS, xcd = id % XCDS, i = id / XCDS;
  id = xcd < extra ? xcd * (per + 1) + i : extra * (per + 1) + (xcd - extra) * per + i;
  Task t;
  const int perHead = rows * qTiles, rest = id % perHead;
  t.h = id / perHead;
  const int group = rest / (rows * C::QTILE_GROUP), width = min(C::QTILE_GROUP, qTiles - group * C::QTILE_GROUP);
  const int inGroup = rest - group * rows * C::QTILE_GROUP;
  t.row = inGroup / width;
  t.qTile = group * C::QTILE_GROUP + inGroup % width;
  return t;
}

template <class C>
struct Tile {
  _Float16 k[C::KEYS][C::D + LDS_PAD];    // k[kLdsRow(key)][d]
  _Float16 vt[C::D][C::KEYS + LDS_PAD];   // vt[d][vtColumn(d, key)]
};
// K is stored in the order the score MFMAs read it: row 16b + p of a chunk is the key of MFMA row p of half b, so
// that the lanes of a read take consecutive rows, which start on different banks
__device__ __forceinline__ int kLdsRow(int key) {
  return (key & ~31) | (key >> 2 & 1) << 4 | (key >> 3 & 3) << 2 | (key & 3);
}
// V^T row d holds its keys XOR-swizzled in 16-key steps by d / 8, which keeps every aligned 8 keys contiguous for the
// MFMA reads and puts the four d slices a wavefront's 16 keys are stored to (TileLoad::store) on different banks
template <class C>
__device__ __forceinline__ int vtColumn(int d, int key) { return key ^ ((d / 8 * 16) & (C::KEYS - 1)); }

// One thread's share of a K and V tile in flight from global memory to LDS: (key, 8-wide d slice) pairs
template <class C>
struct TileLoad {
  static constexpr int SLICES = C::KEYS * C::D / 8, PER_THREAD = (SLICES + C::THREADS - 1) / C::THREADS;
  half8v k[PER_THREAD], v[PER_THREAD];

  __device__ static int slice(int s) { return threadIdx.x + s * C::THREADS; }
  __device__ static int key(int s) { return slice(s) / (C::D / 8); }
  __device__ static int d(int s) { return slice(s) % (C::D / 8) * 8; }
  __device__ static bool mine(int s) { return SLICES % C::THREADS == 0 || slice(s) < SLICES; }

  // kTile, vTile: the tile's first key. With GUARD, keys past n read as zeros: their scores are masked, but V must be
  // finite for P = 0 to contribute nothing.
  template <bool GUARD>
  __device__ void load(const _Float16* kTile, const _Float16* vTile, int stride, int keysLeft) {
#pragma unroll
    for (int s = 0; s < PER_THREAD; ++s) {
      if (!mine(s)) continue;
      const int offset = key(s) * stride + d(s);
      const half8v zero = {};
      const bool real = !GUARD || key(s) < keysLeft;
      k[s] = real ? load8(kTile + offset) : zero;
      v[s] = real ? load8(vTile + offset) : zero;
    }
  }
  __device__ void store(Tile<C>& t) const {
#pragma unroll
    for (int s = 0; s < PER_THREAD; ++s) {
      if (!mine(s)) continue;
      *reinterpret_cast<half8v*>(&t.k[kLdsRow(key(s))][d(s)]) = k[s];
#pragma unroll
      for (int i = 0; i < 8; ++i) t.vt[d(s) + i][vtColumn<C>(d(s) + i, key(s))] = v[s][i];
    }
  }
};

// One 16-query block of a wavefront: its Q operand, online softmax state and O^T accumulator
struct NoTail {};
template <class C>
struct QueryBlock {
  half8v q[C::D >= 32 ? C::D / 32 : 1];   // Q as it is in qkvg (plus the query bias, see gridK), d = 32kd + 8g ..+ 7
  // the last 16 d of a head width that is not a multiple of 32, d = D - 16 + 4g ..+ 3: a k = 16 product
  [[no_unique_address]] std::conditional_t<C::D % 32 != 0, half4v, NoTail> qTail;
  float m = 0.f;         // the shift of the scores: at least their running maximum less RESCALE_AT, in all four lanes
  float4v l = {};        // the sum of exp2(score - m), in every element
  float4v o[C::D / 16] = {};
};

// bias[c] = bias[query][key0 + 32c + 8g ..+ 7], biasTile pointing at key0. With GUARD a slice starting at or past
// keysLeft is not loaded; one starting before lies within the row's biasStride, a multiple of 8, and its columns past
// keysLeft are padding (tileScores zeroes them).
template <class C, bool GUARD>
__device__ __forceinline__ void loadBias(const _Float16* biasTile, int keysLeft, half8v (&bias)[C::CHUNKS]) {
  const int g = (threadIdx.x >> 4) & 3;
#pragma unroll
  for (int c = 0; c < C::CHUNKS; ++c) {
    const int key = 32 * c + 8 * g;
    const half8v zero = {};
    bias[c] = !GUARD || key < keysLeft ? load8(biasTile + key) : zero;
  }
}

// The bias is added by the matrix cores too: S^T(half b) += E_b B, with B the bias of the chunk's 32 keys as loaded
// (B[k][query p] = bias[query p][chunk key k], already the B operand layout) and E_b the 0/1 matrix that picks row
// p's key, 8 (p >> 2) + 4b + (p & 3). Lane (p, g) of E_b holds its one 1 when g == p >> 2.
__device__ __forceinline__ half8v biasSelector(int b) {
  const int p = threadIdx.x & 15, g = (threadIdx.x >> 4) & 3;
  half8v e = {};
#pragma unroll
  for (int j = 0; j < 8; ++j) e[j] = g == p >> 2 && j == 4 * b + (p & 3) ? 1 : 0;
  return e;
}

// Scores of one tile for one query block less the shift m, in log2 units (qkScale = scale log2 e): s[c][j] is key
// 32c + 8g + j. TAIL masks keys >= keysLeft. Q rounded to f16 after the scaling, so that the product, bias and shift
// share one accumulator, is about 5% faster, but moved a 1,208-token fold 2 A from the f32 path.
template <class C, bool TAIL>
__device__ __forceinline__ void tileScores(const Tile<C>& t, const QueryBlock<C>& qb, const half8v (&bias)[C::CHUNKS],
                                           const half8v (&select)[2], int keysLeft, float qkScale,
                                           float (&s)[C::CHUNKS][8]) {
  const int p = threadIdx.x & 15, g = (threadIdx.x >> 4) & 3;
#pragma unroll
  for (int c = 0; c < C::CHUNKS; ++c) {
    // the selector multiplies every key's bias of the chunk (by 0 for the others), so a NaN or infinity in the padding
    // columns would reach the real keys: in the last tile, the keys past keysLeft are zeroed first
    half8v bc = bias[c];
    if constexpr (TAIL) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (32 * c + 8 * g + j >= keysLeft) bc[j] = 0;
      }
    }
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const int row = 32 * c + 16 * b + p;   // K of the key 32c + 8 (p >> 2) + 4b + (p & 3)
      float4v acc = {-qb.m, -qb.m, -qb.m, -qb.m}, dot = {};
      acc = mfma16x16x32(select[b], bc, acc);
#pragma unroll
      for (int kd = 0; kd < C::D / 32; ++kd) dot = mfma16x16x32(load8(&t.k[row][32 * kd + 8 * g]), qb.q[kd], dot);
      if constexpr (C::D % 32 != 0) dot = mfma16x16x16(load4(&t.k[row][C::D - 16 + 4 * g]), qb.qTail, dot);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = 4 * b + i;
        s[c][j] = TAIL && 32 * c + 8 * g + j >= keysLeft ? -INFINITY : fmaf(dot[i], qkScale, acc[i]);
      }
    }
  }
}

// The online softmax update and O^T += V^T P^T, L += 1 P^T for one tile and query block. On the first tile, which
// always holds key 0, the shift becomes the tile's maximum.
template <class C>
__device__ __forceinline__ void tileAccumulate(const Tile<C>& t, QueryBlock<C>& qb, float (&s)[C::CHUNKS][8],
                                               bool first) {
  const int p = threadIdx.x & 15, g = (threadIdx.x >> 4) & 3;
  float mTile = s[0][0];
#pragma unroll
  for (int c = 0; c < C::CHUNKS; ++c) {
#pragma unroll
    for (int j = 0; j < 8; ++j) mTile = fmaxf(mTile, s[c][j]);
  }
  mTile = maxAcrossGroups(mTile);
  if (first || __any(mTile > RESCALE_AT)) {   // uniform over the wavefront
    const float shift = first ? mTile : fmaxf(mTile, 0.f);
    // nothing is accumulated before the first tile, whose shift may be far below 0 (exp2(-shift) = inf)
    const float alpha = first ? 1.f : __builtin_amdgcn_exp2f(-shift);
    qb.m += shift;
    qb.l *= alpha;
#pragma unroll
    for (int db = 0; db < C::D / 16; ++db) qb.o[db] *= alpha;
#pragma unroll
    for (int c = 0; c < C::CHUNKS; ++c) {
#pragma unroll
      for (int j = 0; j < 8; ++j) s[c][j] -= shift;
    }
  }
  const half8v ones = {1, 1, 1, 1, 1, 1, 1, 1};
#pragma unroll
  for (int c = 0; c < C::CHUNKS; ++c) {
    half8v pt;
#pragma unroll
    for (int j = 0; j < 8; ++j) pt[j] = (_Float16)__builtin_amdgcn_exp2f(s[c][j]);
#pragma unroll
    for (int db = 0; db < C::D / 16; ++db) {
      const int d = 16 * db + p;
      qb.o[db] = mfma16x16x32(load8(&t.vt[d][vtColumn<C>(d, 32 * c + 8 * g)]), pt, qb.o[db]);
    }
    qb.l = mfma16x16x32(ones, pt, qb.l);
  }
}

enum class Next { NONE, FULL, PARTIAL };   // the tile after the current one

template <class C>
struct Kernel {
  Tile<C>* tiles;   // two, in LDS
  const _Float16* kRow;
  const _Float16* vRow;
  int stride, n;
  float qkScale;
  half8v biasSelect[2];
  QueryBlock<C> qbs[C::QBLOCKS];
  const _Float16* biasRows[C::QBLOCKS];
  TileLoad<C> next;                      // K and V of the next tile, on their way to LDS
  half8v bias[C::QBLOCKS][C::CHUNKS];    // a query block's bias for the current tile, then for the next

  template <bool GUARD>
  __device__ void prefetchKV(int key0) {
    const size_t offset = (size_t)key0 * stride;
    next.template load<GUARD>(kRow + offset, vRow + offset, stride, n - key0);
  }
  template <bool GUARD>
  __device__ void prefetchBias(int b, int key0) {
    loadBias<C, GUARD>(biasRows[b] + key0, n - key0, bias[b]);
  }
  // tile ti from LDS buffer ti & 1, with tile ti + 1 loading into registers and then the other buffer
  template <bool TAIL, Next NEXT>
  __device__ void step(int ti) {
    const int key0 = ti * C::KEYS;
    if (NEXT != Next::NONE) prefetchKV<NEXT == Next::PARTIAL>(key0 + C::KEYS);
    const Tile<C>& t = tiles[ti & 1];
#pragma unroll
    for (int b = 0; b < C::QBLOCKS; ++b) {
      float s[C::CHUNKS][8];
      tileScores<C, TAIL>(t, qbs[b], bias[b], biasSelect, n - key0, qkScale, s);
      if (NEXT != Next::NONE) prefetchBias<NEXT == Next::PARTIAL>(b, key0 + C::KEYS);
      tileAccumulate<C>(t, qbs[b], s, ti == 0);
    }
    // the other buffer was last read in the previous step, before the barrier that ended it
    if (NEXT != Next::NONE) next.store(tiles[(ti + 1) & 1]);
    __syncthreads();
  }
};

// Q of a query's d slice [d0, d0 + N) for the B operand, with qBias[d0 ..] (f32) added before the rounding to f16
template <bool QBIAS, int N>
__device__ __forceinline__ _Float16 __attribute__((ext_vector_type(N))) loadQ(const _Float16* q, const float* qBias, int d0) {
  _Float16 __attribute__((ext_vector_type(N))) x = *reinterpret_cast<const _Float16 __attribute__((ext_vector_type(N)))*>(q + d0);
  if constexpr (QBIAS) {
#pragma unroll
    for (int i = 0; i < N; ++i) x[i] = (_Float16)((float)x[i] + qBias[d0 + i]);
  }
  return x;
}

// QBIAS: qBias[W] is added to q (the token attention's query bias)
template <class C, bool QBIAS = false>
__global__ void __launch_bounds__(C::THREADS) gridK(const _Float16* __restrict__ qkvg, const _Float16* __restrict__ bias,
                                                    int biasStride, _Float16* __restrict__ out, int n, int heads,
                                                    int rows, float qkScale, const float* __restrict__ qBias = nullptr) {
  constexpr int D = C::D;
  __shared__ alignas(16) Tile<C> tiles[2];   // (read and written 16 bytes at a time)
  const int W = heads * D, stride = 4 * W, qTiles = (n - 1) / C::QUERIES + 1;
  const Task task = workgroupTask<C>(blockIdx.x, gridDim.x, rows, qTiles);
  const int wave = threadIdx.x / WAVE, p = threadIdx.x & 15, g = (threadIdx.x >> 4) & 3;
  const _Float16* rowBase = qkvg + (size_t)task.row * n * stride + task.h * D;

  Kernel<C> k;
  k.tiles = tiles; k.kRow = rowBase + W; k.vRow = rowBase + 2 * W; k.stride = stride; k.n = n; k.qkScale = qkScale;
  k.biasSelect[0] = biasSelector(0);
  k.biasSelect[1] = biasSelector(1);
  int queries[C::QBLOCKS];
#pragma unroll
  for (int b = 0; b < C::QBLOCKS; ++b) {
    queries[b] = task.qTile * C::QUERIES + (wave * C::QBLOCKS + b) * 16 + p;
    const int qClamped = min(queries[b], n - 1);   // a query past n computes a copy of the last and is not stored
    if constexpr (QBIAS || D % 32 != 0) {
      const _Float16* q = rowBase + (size_t)qClamped * stride;
      const float* qb = QBIAS ? qBias + task.h * D : nullptr;
#pragma unroll
      for (int kd = 0; kd < D / 32; ++kd) k.qbs[b].q[kd] = loadQ<QBIAS, 8>(q, qb, 32 * kd + 8 * g);
      if constexpr (D % 32 != 0) k.qbs[b].qTail = loadQ<QBIAS, 4>(q, qb, D - 16 + 4 * g);
    } else {
#pragma unroll
      for (int kd = 0; kd < D / 32; ++kd) k.qbs[b].q[kd] = load8(rowBase + (size_t)qClamped * stride + 32 * kd + 8 * g);
    }
    k.biasRows[b] = bias + ((size_t)task.h * n + qClamped) * biasStride;
  }

  const int fullTiles = n / C::KEYS;
  const bool tail = n % C::KEYS != 0;
  k.template prefetchKV<true>(0);
#pragma unroll
  for (int b = 0; b < C::QBLOCKS; ++b) k.template prefetchBias<true>(b, 0);
  k.next.store(tiles[0]);
  __syncthreads();
  for (int ti = 0; ti + 1 < fullTiles; ++ti) k.template step<false, Next::FULL>(ti);
  if (fullTiles > 0) {
    if (tail) k.template step<false, Next::PARTIAL>(fullTiles - 1);
    else k.template step<false, Next::NONE>(fullTiles - 1);
  }
  if (tail) k.template step<true, Next::NONE>(fullTiles);

  // lane (p, g) holds O^T[16 db + 4g + i][query p]
#pragma unroll
  for (int b = 0; b < C::QBLOCKS; ++b) {
    if (queries[b] >= n) continue;
    const float invL = 1.f / k.qbs[b].l[0];
    const size_t pos = (size_t)task.row * n + queries[b];
    const _Float16* gate = qkvg + pos * stride + 3 * W + task.h * D;
    _Float16* o = out + pos * W + task.h * D;
#pragma unroll
    for (int db = 0; db < D / 16; ++db) {
      const int d = 16 * db + 4 * g;
      const half4v gl = *reinterpret_cast<const half4v*>(gate + d);
      half4v r;
#pragma unroll
      for (int i = 0; i < 4; ++i) r[i] = (_Float16)(k.qbs[b].o[db][i] * invL / (1.f + __expf(-(float)gl[i])));
      *reinterpret_cast<half4v*>(o + d) = r;
    }
  }
}

// The 32-wide grid attention with its wavefronts specialised: of each pair of wavefronts sharing 16 QBLOCKS queries,
// the score wavefront computes the scores and the online softmax (the VALU work) and the accumulating one P V and the
// row sums (most of the MFMA work), so that the two run on a SIMD at the same time instead of in turn. Only P (f16)
// and the rescaling factors cross between them, through LDS, lane (p, g) to lane (p, g). The accumulating wavefronts
// run one tile behind: in step s the score wavefronts do tile s and the accumulating ones tile s - 1, one barrier a
// step, every LDS buffer double-buffered.
template <int PAIRS_, int QBLOCKS_, int CHUNKS_, int QTILE_GROUP_>
struct WsConfig : Config<32, PAIRS_, QBLOCKS_, CHUNKS_, QTILE_GROUP_> {
  static constexpr int PAIRS = PAIRS_, THREADS = 2 * PAIRS * WAVE, ROLE_THREADS = PAIRS * WAVE;
};
using GridWsConfig = WsConfig<4, 2, 2, 8>;

template <class C>
struct WsShared {
  Tile<C> tiles[2];                                      // k read by the score, vt by the accumulating wavefronts
  half8v p[2][C::PAIRS][C::QBLOCKS][C::CHUNKS][WAVE];   // P^T, as the B operand of lane (p, g)
  float alpha[2][C::PAIRS][C::QBLOCKS][16];              // a query's rescaling of O and L before the tile
};

// One role's share of K or V of a tile, global memory to registers to LDS: (key, 8-wide d slice) pairs
template <class C>
struct HalfTileLoad {
  static constexpr int SLICES = C::KEYS * C::D / 8, PER_THREAD = (SLICES + C::ROLE_THREADS - 1) / C::ROLE_THREADS;
  half8v x[PER_THREAD];
  int lt;   // the thread within its role

  __device__ int key(int s) const { return (lt + s * C::ROLE_THREADS) / (C::D / 8); }
  __device__ int d(int s) const { return (lt + s * C::ROLE_THREADS) % (C::D / 8) * 8; }
  __device__ bool mine(int s) const { return SLICES % C::ROLE_THREADS == 0 || lt + s * C::ROLE_THREADS < SLICES; }
  template <bool GUARD>
  __device__ void load(const _Float16* tile, int stride, int keysLeft) {
#pragma unroll
    for (int s = 0; s < PER_THREAD; ++s) {
      if (!mine(s)) continue;
      const half8v zero = {};
      x[s] = !GUARD || key(s) < keysLeft ? load8(tile + key(s) * stride + d(s)) : zero;
    }
  }
  __device__ void storeK(Tile<C>& t) const {
#pragma unroll
    for (int s = 0; s < PER_THREAD; ++s) {
      if (mine(s)) *reinterpret_cast<half8v*>(&t.k[kLdsRow(key(s))][d(s)]) = x[s];
    }
  }
  __device__ void storeVt(Tile<C>& t) const {
#pragma unroll
    for (int s = 0; s < PER_THREAD; ++s) {
      if (!mine(s)) continue;
#pragma unroll
      for (int i = 0; i < 8; ++i) t.vt[d(s) + i][vtColumn<C>(d(s) + i, key(s))] = x[s][i];
    }
  }
};

// The score wavefront of pair `pair`: Q, the bias and the shift m of its query blocks
template <class C>
struct WsScore {
  WsShared<C>* sh;
  const _Float16* kRow;
  int stride, n, pair;
  float qkScale;
  half8v biasSelect[2];
  QueryBlock<C> qbs[C::QBLOCKS];   // (q and m only)
  const _Float16* biasRows[C::QBLOCKS];
  half8v bias[C::QBLOCKS][C::CHUNKS];
  HalfTileLoad<C> next;

  // P^T of tile ti and the rescaling of the accumulators before it, for one query block
  __device__ void softmax(int ti, int b, float (&s)[C::CHUNKS][8]) {
    const int lane = threadIdx.x & (WAVE - 1), p = lane & 15, g = lane >> 4;
    QueryBlock<C>& qb = qbs[b];
    float mTile = s[0][0];
#pragma unroll
    for (int c = 0; c < C::CHUNKS; ++c) {
#pragma unroll
      for (int j = 0; j < 8; ++j) mTile = fmaxf(mTile, s[c][j]);
    }
    mTile = maxAcrossGroups(mTile);
    float alpha = 1.f;
    const bool first = ti == 0;
    if (first || __any(mTile > RESCALE_AT)) {   // uniform over the wavefront
      const float shift = first ? mTile : fmaxf(mTile, 0.f);
      // nothing is accumulated before the first tile, whose shift may be far below 0 (exp2(-shift) = inf)
      alpha = first ? 1.f : __builtin_amdgcn_exp2f(-shift);
      qb.m += shift;
#pragma unroll
      for (int c = 0; c < C::CHUNKS; ++c) {
#pragma unroll
        for (int j = 0; j < 8; ++j) s[c][j] -= shift;
      }
    }
    const int buf = ti & 1;
    if (g == 0) sh->alpha[buf][pair][b][p] = alpha;
#pragma unroll
    for (int c = 0; c < C::CHUNKS; ++c) {
      half8v pt;
#pragma unroll
      for (int j = 0; j < 8; ++j) pt[j] = (_Float16)__builtin_amdgcn_exp2f(s[c][j]);
      sh->p[buf][pair][b][c][lane] = pt;
    }
  }
  template <bool TAIL, Next NEXT>
  __device__ void step(int ti) {
    const int key0 = ti * C::KEYS;
    if (NEXT != Next::NONE) {
      next.template load<NEXT == Next::PARTIAL>(kRow + (size_t)(key0 + C::KEYS) * stride, stride, n - key0 - C::KEYS);
    }
    const Tile<C>& t = sh->tiles[ti & 1];
#pragma unroll
    for (int b = 0; b < C::QBLOCKS; ++b) {
      float s[C::CHUNKS][8];
      tileScores<C, TAIL>(t, qbs[b], bias[b], biasSelect, n - key0, qkScale, s);
      if (NEXT != Next::NONE) loadBias<C, NEXT == Next::PARTIAL>(biasRows[b] + key0 + C::KEYS, n - key0 - C::KEYS, bias[b]);
      softmax(ti, b, s);
    }
    if (NEXT != Next::NONE) next.storeK(sh->tiles[(ti + 1) & 1]);
  }
  // tile ti of fullTiles (and a partial one after them if tail)
  __device__ void run(int ti, int fullTiles, bool tail) {
    if (ti + 1 < fullTiles) step<false, Next::FULL>(ti);
    else if (ti + 1 == fullTiles) {
      if (tail) step<false, Next::PARTIAL>(ti);
      else step<false, Next::NONE>(ti);
    } else step<true, Next::NONE>(ti);
  }
};

// The accumulating wavefront of pair `pair`: O^T and L of its query blocks
template <class C>
struct WsAccumulate {
  WsShared<C>* sh;
  const _Float16* vRow;
  int stride, n, pair;
  float4v o[C::QBLOCKS][C::D / 16] = {};
  float4v l[C::QBLOCKS] = {};
  HalfTileLoad<C> next;

  __device__ void accumulate(int ti) {
    const int lane = threadIdx.x & (WAVE - 1), p = lane & 15, g = lane >> 4, buf = ti & 1;
    const Tile<C>& t = sh->tiles[buf];
    const half8v ones = {1, 1, 1, 1, 1, 1, 1, 1};
#pragma unroll
    for (int b = 0; b < C::QBLOCKS; ++b) {
      const float alpha = sh->alpha[buf][pair][b][p];
      if (__any(alpha != 1.f)) {
        l[b] *= alpha;
#pragma unroll
        for (int db = 0; db < C::D / 16; ++db) o[b][db] *= alpha;
      }
#pragma unroll
      for (int c = 0; c < C::CHUNKS; ++c) {
        const half8v pt = sh->p[buf][pair][b][c][lane];
#pragma unroll
        for (int db = 0; db < C::D / 16; ++db) {
          const int d = 16 * db + p;
          o[b][db] = mfma16x16x32(load8(&t.vt[d][vtColumn<C>(d, 32 * c + 8 * g)]), pt, o[b][db]);
        }
        l[b] = mfma16x16x32(ones, pt, l[b]);
      }
    }
  }
  // step s of fullTiles + tail steps and one more: V of tile s in, tile s - 1 accumulated
  __device__ void run(int s, int fullTiles, bool tail) {
    const int tiles = fullTiles + tail, key0 = s * C::KEYS;
    if (s < fullTiles) next.template load<false>(vRow + (size_t)key0 * stride, stride, n - key0);
    else if (s < tiles) next.template load<true>(vRow + (size_t)key0 * stride, stride, n - key0);
    if (s > 0) accumulate(s - 1);
    if (s < tiles) next.storeVt(sh->tiles[s & 1]);
  }
};

template <class C>
__global__ void __launch_bounds__(C::THREADS) gridWsK(const _Float16* __restrict__ qkvg,
                                                      const _Float16* __restrict__ bias, int biasStride,
                                                      _Float16* __restrict__ out, int n, int heads, int rows,
                                                      float qkScale) {
  constexpr int D = C::D;
  static_assert(D == 32, "the score wavefront's Q is one k = 32 operand");
  __shared__ alignas(16) WsShared<C> sh;
  const int W = heads * D, stride = 4 * W, qTiles = (n - 1) / C::QUERIES + 1;
  const Task task = workgroupTask<C>(blockIdx.x, gridDim.x, rows, qTiles);
  const int wave = threadIdx.x / WAVE, p = threadIdx.x & 15, g = (threadIdx.x >> 4) & 3;
  const bool scorer = __builtin_amdgcn_readfirstlane(wave) < C::PAIRS;   // (as a scalar: the roles branch on it)
  const int pair = scorer ? wave : wave - C::PAIRS;
  const _Float16* rowBase = qkvg + (size_t)task.row * n * stride + task.h * D;
  int queries[C::QBLOCKS];
#pragma unroll
  for (int b = 0; b < C::QBLOCKS; ++b) queries[b] = task.qTile * C::QUERIES + (pair * C::QBLOCKS + b) * 16 + p;
  const int fullTiles = n / C::KEYS;
  const bool tail = n % C::KEYS != 0;
  const int steps = fullTiles + tail + 1;

  if (scorer) {
    WsScore<C> sc;
    sc.sh = &sh; sc.kRow = rowBase + W; sc.stride = stride; sc.n = n; sc.pair = pair; sc.qkScale = qkScale;
    sc.next.lt = threadIdx.x;
    sc.biasSelect[0] = biasSelector(0);
    sc.biasSelect[1] = biasSelector(1);
#pragma unroll
    for (int b = 0; b < C::QBLOCKS; ++b) {
      const int qClamped = min(queries[b], n - 1);   // a query past n computes a copy of the last and is not stored
      sc.qbs[b].q[0] = load8(rowBase + (size_t)qClamped * stride + 8 * g);
      sc.biasRows[b] = bias + ((size_t)task.h * n + qClamped) * biasStride;
      loadBias<C, true>(sc.biasRows[b], n, sc.bias[b]);
    }
    sc.next.template load<true>(sc.kRow, stride, n);
    sc.next.storeK(sh.tiles[0]);
    __syncthreads();
    for (int s = 0; s < steps; ++s) {
      if (s + 1 < steps) sc.run(s, fullTiles, tail);
      __syncthreads();
    }
    return;
  }
  WsAccumulate<C> ac;
  ac.sh = &sh; ac.vRow = rowBase + 2 * W; ac.stride = stride; ac.n = n; ac.pair = pair;
  ac.next.lt = threadIdx.x - C::ROLE_THREADS;
  __syncthreads();
  for (int s = 0; s < steps; ++s) {
    ac.run(s, fullTiles, tail);
    __syncthreads();
  }

  // lane (p, g) holds O^T[16 db + 4g + i][query p]
#pragma unroll
  for (int b = 0; b < C::QBLOCKS; ++b) {
    if (queries[b] >= n) continue;
    const float invL = 1.f / ac.l[b][0];
    const size_t pos = (size_t)task.row * n + queries[b];
    const _Float16* gate = qkvg + pos * stride + 3 * W + task.h * D;
    _Float16* o = out + pos * W + task.h * D;
#pragma unroll
    for (int db = 0; db < D / 16; ++db) {
      const int d = 16 * db + 4 * g;
      const half4v gl = *reinterpret_cast<const half4v*>(gate + d);
      half4v r;
#pragma unroll
      for (int i = 0; i < 4; ++i) r[i] = (_Float16)(ac.o[b][db][i] * invL / (1.f + __expf(-(float)gl[i])));
      *reinterpret_cast<half4v*>(o + d) = r;
    }
  }
}

// whether gridRun takes this process's unmasked 32-wide grid attention: an MI350-series GPU (gfx950), unless
// --no-mfma-attn keeps flashGrid2R
inline bool ready() {
  static const bool on = [] {
    if (proc().noMfmaAttn) return false;
    int d; hipDeviceProp_t p; CK(cudaGetDevice(&d)); CK(hipGetDeviceProperties(&p, d));
    return !strncmp(p.gcnArchName, "gfx950", 6);
  }();
  return on;
}
// whether tokenRun takes this process's diffusion token attention: an MI350-series GPU (gfx950), unless
// --no-mfma-token-attn keeps flashGridHalf
inline bool tokenReady() {
  static const bool on = [] {
    if (proc().noMfmaTokenAttn) return false;
    int d; hipDeviceProp_t p; CK(cudaGetDevice(&d)); CK(hipGetDeviceProperties(&p, d));
    return !strncmp(p.gcnArchName, "gfx950", 6);
  }();
  return on;
}
// whether templateRun takes this process's template stack attention: an MI350-series GPU (gfx950), unless
// --no-mfma-tmpl-attn keeps flashGridHalf
inline bool templateReady() {
  static const bool on = [] {
    if (proc().noMfmaTmplAttn) return false;
    int d; hipDeviceProp_t p; CK(cudaGetDevice(&d)); CK(hipGetDeviceProperties(&p, d));
    return !strncmp(p.gcnArchName, "gfx950", 6);
  }();
  return on;
}
// The launches of rows grid rows of C's kernel: launch(first row, rows) for each, a launch's work-items below 2^32
template <class C, class Launch>
void launchRows(const char* what, int n, int heads, int stride, size_t rows, Launch launch) {
  if (n <= 0 || rows == 0) return;
  const size_t qTiles = (size_t)(n - 1) / C::QUERIES + 1, rowStride = 4 * (size_t)heads * C::D;
  // the kernel's 32-bit offsets within a K or V tile
  if (heads <= 0 || stride % 8 || rowStride * C::KEYS > INT_MAX) {
    fprintf(stderr, "mfmaa::%s: %d heads, bias stride %d not supported\n", what, heads, stride); lfExit(1);
  }
  const size_t per = std::max<size_t>(1, (((size_t)1 << 32) - 1) / ((size_t)C::THREADS * heads * qTiles));
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    if (r * heads * qTiles * C::THREADS >= (size_t)1 << 32) {
      fprintf(stderr, "mfmaa::%s: %d tokens x %d heads is too large for one launch\n", what, n, heads); lfExit(1);
    }
    launch(at, r, (unsigned)(r * heads * qTiles));
  }
}
// flashGrid2R's unmasked dense call (qkvg's own strides, no query bias), for head width 32 and stride a multiple of 8
inline void gridRun(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale) {
  using C = GridWsConfig;
  const size_t rowStride = 4 * (size_t)heads * C::D;
  launchRows<C>("gridRun", n, heads, stride, rows, [&](size_t at, size_t r, unsigned blocks) {
#if !defined(__HIP_DEVICE_COMPILE__) || LF_MFMAA     // (no other target's device code holds the kernel)
    gridWsK<C><<<blocks, C::THREADS, 0, STREAM>>>(
      reinterpret_cast<const _Float16*>(qkvg + at * n * rowStride), reinterpret_cast<const _Float16*>(bias), stride,
      reinterpret_cast<_Float16*>(out + at * n * heads * C::D), n, heads, (int)r, scale * LOG2E);
#endif
  });
}
// The diffusion transformer's token attention (flashGridHalf's unmasked dense call: every query, rows from 0), head
// width 48: q + qBias (qBias [heads * 48] f32, or null) against every key, bias stride a multiple of 8
inline void tokenRun(const half* qkvg, const half* bias, int stride, const float* qBias, half* out, int n, int heads,
                     size_t rows, float scale) {
  using C = TokenConfig;
  const size_t rowStride = 4 * (size_t)heads * C::D;
  launchRows<C>("tokenRun", n, heads, stride, rows, [&](size_t at, size_t r, unsigned blocks) {
#if !defined(__HIP_DEVICE_COMPILE__) || LF_MFMAA     // (no other target's device code holds the kernel)
    const auto* q = reinterpret_cast<const _Float16*>(qkvg + at * n * rowStride);
    const auto* b = reinterpret_cast<const _Float16*>(bias);
    auto* o = reinterpret_cast<_Float16*>(out + at * n * heads * C::D);
    if (qBias) gridK<C, true><<<blocks, C::THREADS, 0, STREAM>>>(q, b, stride, o, n, heads, (int)r, scale * LOG2E, qBias);
    else gridK<C><<<blocks, C::THREADS, 0, STREAM>>>(q, b, stride, o, n, heads, (int)r, scale * LOG2E);
#endif
  });
}
// The template stack's triangle attention: flashGridHalf's unmasked dense call at head width 16 (qkvg's own strides,
// no query bias), bias stride a multiple of 8. A template, so that only a program that calls it (cf-af3) holds the
// kernel.
template <class C = TemplateConfig>
void templateRun(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale) {
  const size_t rowStride = 4 * (size_t)heads * C::D;
  launchRows<C>("templateRun", n, heads, stride, rows, [&](size_t at, size_t r, unsigned blocks) {
#if !defined(__HIP_DEVICE_COMPILE__) || LF_MFMAA     // (no other target's device code holds the kernel)
    gridK<C><<<blocks, C::THREADS, 0, STREAM>>>(
      reinterpret_cast<const _Float16*>(qkvg + at * n * rowStride), reinterpret_cast<const _Float16*>(bias), stride,
      reinterpret_cast<_Float16*>(out + at * n * heads * C::D), n, heads, (int)r, scale * LOG2E);
#endif
  });
}
}  // namespace mfmaa
#else
namespace mfmaa {     // (NVIDIA GPUs: never taken)
inline bool ready() { return false; }
template <class... A> inline void gridRun(A&&...) {}
inline bool tokenReady() { return false; }
template <class... A> inline void tokenRun(A&&...) {}
inline bool templateReady() { return false; }
template <class... A> inline void templateRun(A&&...) {}
}  // namespace mfmaa
#endif
