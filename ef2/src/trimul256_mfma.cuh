// ESMFold2's 256-channel triangle multiplication, its input and output stages, on CDNA's matrix cores in their own
// operand layouts (af3/src/fused256.cuh's triIn256K and triangleOutK run on the mma.sync fragment layouts, mfma.cuh):
//   triInRun:  a, b = projection * sigmoid(gate) * mask, channel-major f16 over the padded plane, and the gating
//              linear t2, row-major f16 (triIn256K's contract with f16 planes and an f32 pair);
//   triOutRun: pair += (LN(prod) Wout) * sigmoid(t2), the product f32 and channel-major, the pair f32 (triangleOutK's
//              contract with an f32 product).
//
// With v_mfma_f32_16x16x32_f16 a lane (p, g) (p = lane & 15, g = lane >> 4) holds A[p][8g .. 8g + 7] and
// B[8g .. 8g + 7][p], and D[4g + i][p]. The LN'd rows serve as either operand from the same registers (A = X, or B =
// X^T), and so do the packed weights (B = W, or A = W^T), so each output takes the orientation that stores whole
// words: D = X W for the channel-major a and b (lane (p, g): rows 4g .. 4g + 3 of column p), D^T = W^T X^T for the
// row-major t2 and the pair update (lane (p, g): columns 4g .. 4g + 3 of row p).
//
// The input stage is two kernels. lnK LayerNorms the pair into f16 rows over the padded plane (zero rows for padding),
// once. projK keeps the weights in registers: the 1280 output columns are 16 channel groups of five 16-column tiles (the
// projection's a and b columns of 16 channels, their gates', and the same 16 columns of the gating linear), 5 tiles x 8
// k-blocks = 160 VGPRs a lane a group; a wavefront holds two groups (320 VGPRs: one wavefront a SIMD), a workgroup of four
// wavefronts half the groups, so workgroups come in pairs that take the same 16-row blocks. Each wavefront reads its
// block's rows straight from memory (L2 serves the other seven).
// The output stage keeps two 16-column tiles of Wout a wavefront (64 VGPRs) and turns each tile of the channel-major
// product into rows through LDS, as f32, before its centre norm.
//
// The numerics: the LayerNorms in f32 (two-pass variance, sums taken pairwise) rounded to f16, f16 products with f32
// accumulation, outputs rounded once; a masked or padding pair's a and b are exactly zero whatever its row holds. The
// output stage normalizes the f32 product as it is, where triangleOutK first rounds it to a bf16 tile (its update's
// error against fp64 is about a ninth of triangleOutK's). step<true>: each MFMA from zero, added to the sum in f32 (an
// f16 MFMA does not return its products and C rounded once; af3/src/trimul_mfma.cuh's mmaAdd).
#pragma once
#if defined(__HIP__)
#include <climits>
#include <cstring>
#include <cstdint>
#include <map>

namespace mfma256 {
// Each MFMA from zero (step<true>) or through C: the input stage's outputs are f16, whose rounding hides the difference
// (on the real activations the error against fp64 moved by under 1e-5 relative either way), so its products accumulate
// through C; the output stage's f32 update starts each from zero.
constexpr bool IN_ZERO = false, OUT_ZERO = true;
// The device passes that hold the kernels: gfx950's and gfx942's (deviceOk() is theirs alone)
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx950__) || defined(__gfx942__)
#define LF_MFMA256_BUILT 1
#else
#define LF_MFMA256_BUILT 0
#endif

typedef _Float16 h4v __attribute__((ext_vector_type(4)));
typedef _Float16 h8v __attribute__((ext_vector_type(8)));
typedef float f4v __attribute__((ext_vector_type(4)));

constexpr int C = 256;                   // the pair's channels
constexpr int KB = C / 32;               // k-blocks
constexpr int WAVE = 64;
constexpr int WAVES = 8;
constexpr int THREADS = WAVES * WAVE;
constexpr int FRAG = WAVE * 8;           // one operand's halves, 16 bytes a lane
constexpr int IN_TILES = 5;              // a channel group's 16-column tiles
constexpr int IN_GROUPS = C / 16;        // channel groups, WAVES a workgroup
constexpr int IN_PACKED = IN_GROUPS * IN_TILES * KB * FRAG;
constexpr int OUT_TILES = C / 16 / WAVES;
constexpr int OUT_PACKED = WAVES * OUT_TILES * KB * FRAG;
constexpr int LN_LANES = 16;             // lanes a row in the LayerNorms, 16 channels each
constexpr int LN_THREADS = 256;
constexpr int LN_ROWS = LN_THREADS / LN_LANES;
constexpr unsigned LN_MAX_GROUPS = 1u << 20;   // (lnK's grid; past it the workgroups stride)
constexpr int OUT_ROWS = 32;             // the output stage's rows a tile
constexpr int LDR = C + 16;              // a product row in LDS, f32 words (16 rows a wave's LN reads, on distinct banks)
constexpr int LDX = C + 8;               // an LN'd row in LDS, halves
static_assert(OUT_TILES * 16 * WAVES == C, "the column split");
static_assert(OUT_ROWS * LN_LANES == THREADS && THREADS / 2 == C, "a thread loads half a tile's rows of one channel");

// The device the kernels are built for (LF_MFMA256_BUILT); elsewhere the launchers refuse
inline bool deviceOk() {
  static const bool ok = [] {
    int d;
    hipDeviceProp_t p;
    CK(cudaGetDevice(&d)); CK(hipGetDeviceProperties(&p, d));
    return !strncmp(p.gcnArchName, "gfx950", 6) || !strncmp(p.gcnArchName, "gfx942", 6);
  }();
  return ok;
}

#if LF_MFMA256_BUILT
__device__ __forceinline__ f4v mma(h8v a, h8v b, f4v c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx942__)
  // (no 32-deep instruction: two 16-deep ones over the lane's k slots 0-3 and 4-7, which A and B agree on)
  const h4v alo = __builtin_shufflevector(a, a, 0, 1, 2, 3), ahi = __builtin_shufflevector(a, a, 4, 5, 6, 7);
  const h4v blo = __builtin_shufflevector(b, b, 0, 1, 2, 3), bhi = __builtin_shufflevector(b, b, 4, 5, 6, 7);
  c = __builtin_amdgcn_mfma_f32_16x16x16f16(alo, blo, c, 0, 0, 0);
  return __builtin_amdgcn_mfma_f32_16x16x16f16(ahi, bhi, c, 0, 0, 0);
#elif defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_mfma_f32_16x16x32_f16(a, b, c, 0, 0, 0);
#else
  return c;   // (the host pass: never run)
#endif
}
template <bool ZERO>
__device__ __forceinline__ f4v step(h8v a, h8v b, f4v c) {
  if constexpr (ZERO) {
    const f4v zero = {};
    return c + mma(a, b, zero);
  } else {
    return mma(a, b, c);
  }
}

// Packed weights, [16-column tile][k-block][lane][8]: lane (p, g) of tile t, k-block kb holds W[32 kb + 8g + s][column
// p of the tile], s = 0 .. 7. The tiles and their sources:
//   input:  channel group cg's tile t (index 5 cg + t), channel ch = 16 cg + p: t = 0, 1 the projection's a and b
//           columns (Wpg [C][4C]: 2ch, 2ch + 1), 2, 3 their gates' (2C + 2ch, 2C + 2ch + 1), 4 Wg's ([C][C]) column ch;
//   output: tile 2w + t, Wout's ([C][C]) column 32w + 16t + p.
__global__ void packInK(const half* __restrict__ wpg, const half* __restrict__ wg, _Float16* __restrict__ packed) {
  for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < IN_PACKED; e += gridDim.x * blockDim.x) {
    const int s = e % 8, lane = e / 8 % WAVE, f = e / FRAG, kb = f % KB, t = f / KB % IN_TILES, cg = f / KB / IN_TILES;
    const int k = 32 * kb + 8 * (lane >> 4) + s, ch = 16 * cg + (lane & 15);
    const half* src = t == 4 ? wg + (size_t)k * C + ch : wpg + (size_t)k * 4 * C + (t >> 1) * 2 * C + 2 * ch + (t & 1);
    __builtin_memcpy(packed + e, src, sizeof(half));
  }
}
__global__ void packOutK(const half* __restrict__ wout, _Float16* __restrict__ packed) {
  for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < OUT_PACKED; e += gridDim.x * blockDim.x) {
    const int s = e % 8, lane = e / 8 % WAVE, f = e / FRAG, kb = f % KB, tile = f / KB;
    __builtin_memcpy(packed + e, wout + (size_t)(32 * kb + 8 * (lane >> 4) + s) * C + 16 * tile + (lane & 15), sizeof(half));
  }
}

// The padded plane, row q = i * np + j: its pair's index in the pair (and the mask), or none
constexpr size_t NONE = SIZE_MAX;
struct Plane {
  int n, np;
  __device__ size_t pairOf(unsigned q) const {
    const unsigned i = q / (unsigned)np, j = q - i * (unsigned)np;
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : NONE;
  }
  __device__ unsigned t2Row(unsigned q) const { return q; }
};
// The plane transposed: row q = j * np + i is pair (i, j), and t2 keeps Plane's rows, so a and b are written as the
// transposes of Plane's
struct PlaneT {
  int n, np;
  __device__ size_t pairOf(unsigned q) const {
    const unsigned j = q / (unsigned)np, i = q - j * (unsigned)np;
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : NONE;
  }
  __device__ unsigned t2Row(unsigned q) const {
    const unsigned j = q / (unsigned)np, i = q - j * (unsigned)np;
    return i * (unsigned)np + j;
  }
};

// The sum of 16 values as a binary tree, then over a row's 16 lanes the same way: a row of equal values has an exact
// mean, so its deviations are exactly 0
__device__ __forceinline__ float rowSum(const float (&v)[16]) {
  float t8[8], t4[4];
#pragma unroll
  for (int i = 0; i < 8; ++i) t8[i] = v[2 * i] + v[2 * i + 1];
#pragma unroll
  for (int i = 0; i < 4; ++i) t4[i] = t8[2 * i] + t8[2 * i + 1];
  float s = (t4[0] + t4[1]) + (t4[2] + t4[3]);
#pragma unroll
  for (int o = 1; o < LN_LANES; o <<= 1) s += __shfl_xor(s, o);
  return s;
}
// mean and 1/sd of a row's 16-lane slices
__device__ __forceinline__ void rowStats(const float (&v)[16], float& mean, float& inv) {
  mean = rowSum(v) / C;
  float d[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) d[i] = (v[i] - mean) * (v[i] - mean);
  inv = rsqrtf(rowSum(d) / C + 1e-5f);
}
__device__ __forceinline__ float sigmoid(float v) { return __builtin_amdgcn_rcpf(1.f + __expf(-v)); }
__device__ __forceinline__ uint32_t packF16(float lo, float hi) {
  typedef _Float16 h2v __attribute__((ext_vector_type(2)));
  const h2v h = {(_Float16)lo, (_Float16)hi};
  uint32_t w;
  static_assert(sizeof(h) == sizeof(w), "an f16 pair is one word");
  __builtin_memcpy(&w, &h, sizeof(w));
  return w;
}
__device__ __forceinline__ void store2(void* p, uint32_t lo, uint32_t hi) {
  const uint32_t w[2] = {lo, hi};
  __builtin_memcpy(__builtin_assume_aligned(p, 8), w, sizeof(w));
}
__device__ __forceinline__ h8v load8h(const _Float16* p) {
  h8v v;
  __builtin_memcpy(&v, __builtin_assume_aligned(p, 16), sizeof(v));
  return v;
}
__device__ __forceinline__ float gated(float p, float g, float m) { return m == 0.f ? 0.f : p * sigmoid(g) * m; }

// lnK: row q of the padded plane LayerNorm'd into xn[q] (f16, C wide); a padding row is zeros. LN_LANES lanes a row,
// LN_ROWS rows a workgroup a step, the grid striding over the rows.
template <class PL>
__global__ void __launch_bounds__(LN_THREADS) lnK(const float* __restrict__ pair, PL pl, const float* __restrict__ lnScale,
                                                  const float* __restrict__ lnOffset, _Float16* __restrict__ xn, unsigned rows) {
  const int c0 = 16 * (threadIdx.x % LN_LANES);
  float sc[16], of[16];
  __builtin_memcpy(sc, __builtin_assume_aligned(lnScale + c0, 16), sizeof(sc));
  __builtin_memcpy(of, __builtin_assume_aligned(lnOffset + c0, 16), sizeof(of));
  for (size_t base = (size_t)blockIdx.x * LN_ROWS; base < rows; base += (size_t)gridDim.x * LN_ROWS) {
    const size_t q = base + threadIdx.x / LN_LANES;
    const size_t pr = q < rows ? pl.pairOf((unsigned)q) : NONE;
    float v[16] = {};
    if (pr != NONE) __builtin_memcpy(v, __builtin_assume_aligned(pair + pr * C + c0, 16), sizeof(v));
    float mean, inv;
    rowStats(v, mean, inv);   // (every lane: the shuffles want the whole wavefront)
    if (q < rows) {
      h8v o[2];
#pragma unroll
      for (int i = 0; i < 16; ++i) o[i >> 3][i & 7] = pr == NONE ? (_Float16)0.f : (_Float16)((v[i] - mean) * inv * sc[i] + of[i]);
      __builtin_memcpy(__builtin_assume_aligned(xn + q * C + c0, 16), o, sizeof(o));
    }
  }
}

// projK: NW wavefronts a workgroup, GPW channel groups a wavefront; a row's groups are split over SPLIT workgroups
// (consecutive blockIdx.x), and each set of SPLIT takes a contiguous run of 16-row blocks (so the four blocks that share
// a 128-byte line of a and b are written by one wavefront, one after another). A wavefront loads the
// next block's rows while it multiplies this one's.
template <bool ZERO, int GPW, int NW, class PL>
__global__ void __launch_bounds__(NW * WAVE) projK(const _Float16* __restrict__ xn, const float* __restrict__ mask, PL pl,
    const _Float16* __restrict__ packed, _Float16* __restrict__ a, _Float16* __restrict__ b, _Float16* __restrict__ t2) {
  constexpr int SPLIT = IN_GROUPS / (GPW * NW);
  static_assert(SPLIT * GPW * NW == IN_GROUPS, "the groups split evenly");
  const int lane = threadIdx.x & (WAVE - 1), p = lane & 15, g = lane >> 4;
  const int cg0 = (blockIdx.x % SPLIT * NW + threadIdx.x / WAVE) * GPW;
  const unsigned unit = blockIdx.x / SPLIT, units = gridDim.x / SPLIT;
  h8v w[GPW][IN_TILES][KB];
#pragma unroll
  for (int gi = 0; gi < GPW; ++gi) {
#pragma unroll
    for (int t = 0; t < IN_TILES; ++t) {
#pragma unroll
      for (int kb = 0; kb < KB; ++kb) w[gi][t][kb] = load8h(packed + (((cg0 + gi) * IN_TILES + t) * KB + kb) * FRAG + lane * 8);
    }
  }
  const size_t cs = (size_t)pl.np * pl.np;
  const unsigned blocks = (unsigned)(cs / 16);
  auto rowsOf = [&](unsigned rb, h8v (&x)[KB]) {
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) x[kb] = load8h(xn + (size_t)(16 * rb + p) * C + 32 * kb + 8 * g);
  };
  h8v x[KB];
  const unsigned run = (blocks + units - 1) / units, rb0 = unit * run, rb1 = rb0 + run < blocks ? rb0 + run : blocks;
  if (rb0 < rb1) rowsOf(rb0, x);
#pragma unroll 1
  for (unsigned rb = rb0; rb < rb1; ++rb) {
    const unsigned q0 = 16 * rb;
    h8v nx[KB];
    if (rb + 1 < rb1) rowsOf(rb + 1, nx);
    float m[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const size_t pr = pl.pairOf(q0 + 4 * g + i);
      m[i] = pr == NONE ? 0.f : mask ? mask[pr] : 1.f;
    }
#pragma unroll
    for (int gi = 0; gi < GPW; ++gi) {
      const int ch0 = 16 * (cg0 + gi);
      f4v acc[IN_TILES] = {};
#pragma unroll
      for (int kb = 0; kb < KB; ++kb) {
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[t] = step<ZERO>(x[kb], w[gi][t][kb], acc[t]);
        acc[4] = step<ZERO>(w[gi][4][kb], x[kb], acc[4]);
      }
      float va[4], vb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        va[i] = gated(acc[0][i], acc[2][i], m[i]);
        vb[i] = gated(acc[1][i], acc[3][i], m[i]);
      }
      const size_t at = (size_t)(ch0 + p) * cs + q0 + 4 * g;
      store2(a + at, packF16(va[0], va[1]), packF16(va[2], va[3]));
      store2(b + at, packF16(vb[0], vb[1]), packF16(vb[2], vb[3]));
      store2(t2 + (size_t)pl.t2Row(q0 + p) * C + ch0 + 4 * g, packF16(acc[4][0], acc[4][1]), packF16(acc[4][2], acc[4][3]));
    }
    if (rb + 1 < rb1) {
#pragma unroll
      for (int kb = 0; kb < KB; ++kb) x[kb] = nx[kb];
    }
  }
}

// outK: tiles of OUT_ROWS rows of the padded plane. Thread (ch, half) loads 16 rows of channel ch a tile (64 bytes), the
// next tile's while this one is multiplied; LN_LANES threads a row centre-norm it from LDS, channels l, l + 16, ...
template <bool ZERO>
__global__ void __launch_bounds__(THREADS) outK(const float* __restrict__ prod, const _Float16* __restrict__ t2, Plane pl,
    const float* __restrict__ cnScale, const float* __restrict__ cnOffset, const _Float16* __restrict__ packed,
    float* __restrict__ pair) {
  __shared__ alignas(16) float raw[OUT_ROWS * LDR];
  __shared__ alignas(16) _Float16 xs[OUT_ROWS * LDX];   // (read 16 bytes at a time)
  __shared__ float nsc[2 * C];
  const int lane = threadIdx.x & (WAVE - 1), wave = threadIdx.x / WAVE, p = lane & 15, g = lane >> 4;
  for (int c = threadIdx.x; c < 2 * C; c += THREADS) nsc[c] = c < C ? cnScale[c] : cnOffset[c - C];
  h8v w[OUT_TILES][KB];
#pragma unroll
  for (int t = 0; t < OUT_TILES; ++t) {
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) w[t][kb] = load8h(packed + ((wave * OUT_TILES + t) * KB + kb) * FRAG + lane * 8);
  }
  const size_t cs = (size_t)pl.np * pl.np;
  const unsigned tiles = (unsigned)(cs / OUT_ROWS);
  const int ch = threadIdx.x >> 1, r16 = 16 * (threadIdx.x & 1);
  const float* src = prod + (size_t)ch * cs + r16;
  float next[16];
  unsigned tile = blockIdx.x;
  if (tile < tiles) __builtin_memcpy(next, __builtin_assume_aligned(src + (size_t)tile * OUT_ROWS, 16), sizeof(next));
#pragma unroll 1
  for (; tile < tiles; tile += gridDim.x) {
    const unsigned q0 = tile * OUT_ROWS;
#pragma unroll
    for (int i = 0; i < 16; ++i) raw[(r16 + i) * LDR + ch] = next[i];
    if (tile + gridDim.x < tiles)
      __builtin_memcpy(next, __builtin_assume_aligned(src + (size_t)(tile + gridDim.x) * OUT_ROWS, 16), sizeof(next));
    __syncthreads();
    {
      const int row = threadIdx.x / LN_LANES, l = threadIdx.x % LN_LANES;
      float v[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = raw[row * LDR + l + 16 * i];
      float mean, inv;
      rowStats(v, mean, inv);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int c = l + 16 * i;
        xs[row * LDX + c] = (_Float16)((v[i] - mean) * inv * nsc[c] + nsc[C + c]);
      }
    }
    __syncthreads();
    // the epilogue's operands first, so the products cover their latency
    size_t pr[OUT_ROWS / 16];
    h4v gate[OUT_ROWS / 16][OUT_TILES];
    f4v old[OUT_ROWS / 16][OUT_TILES];
#pragma unroll
    for (int rb = 0; rb < OUT_ROWS / 16; ++rb) {
      const unsigned q = q0 + 16 * rb + p;
      pr[rb] = pl.pairOf(q);
#pragma unroll
      for (int t = 0; t < OUT_TILES; ++t) {
        const int c = 16 * (OUT_TILES * wave + t) + 4 * g;
        if (pr[rb] != NONE) {
          __builtin_memcpy(&gate[rb][t], __builtin_assume_aligned(t2 + (size_t)q * C + c, 8), sizeof(h4v));
          __builtin_memcpy(&old[rb][t], __builtin_assume_aligned(pair + pr[rb] * C + c, 16), sizeof(f4v));
        }
      }
    }
#pragma unroll
    for (int rb = 0; rb < OUT_ROWS / 16; ++rb) {
      h8v x[KB];
#pragma unroll
      for (int kb = 0; kb < KB; ++kb) x[kb] = load8h(xs + (16 * rb + p) * LDX + 32 * kb + 8 * g);
#pragma unroll
      for (int t = 0; t < OUT_TILES; ++t) {
        f4v acc = {};
#pragma unroll
        for (int kb = 0; kb < KB; ++kb) acc = step<ZERO>(w[t][kb], x[kb], acc);
        if (pr[rb] == NONE) continue;
        f4v o;
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = old[rb][t][i] + acc[i] * sigmoid((float)gate[rb][t][i]);
        __builtin_memcpy(__builtin_assume_aligned(pair + pr[rb] * C + 16 * (OUT_TILES * wave + t) + 4 * g, 16), &o, sizeof(o));
      }
    }
  }
}

// ---------------------------------------------------------------- launchers
// Weights packed once per weight (cached by address, as the callers cache their tiled weights; FORGET_HOOKS drops them)
template <int N>
inline const _Float16* packed(const half* w0, const half* w1) {
  static LF_TLS std::map<std::pair<const half*, const half*>, _Float16*> packs;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& kv : packs) CK(cudaFreeAsync(kv.second, STREAM)); packs.clear(); });
    hooked = true;
  }
  auto it = packs.find({w0, w1});
  if (it != packs.end()) return it->second;
  _Float16* out = reinterpret_cast<_Float16*>(poolAllocT<half>(N));
  if constexpr (N == IN_PACKED) packInK<<<(N + 255) / 256, 256, 0, STREAM>>>(w0, w1, out);
  else packOutK<<<(N + 255) / 256, 256, 0, STREAM>>>(w0, out);
  return packs[{w0, w1}] = out;
}
template <class K>
inline unsigned residentGroups(K kernel, int threads) {
  int d, cus, perCu = 0;
  CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&cus, cudaDevAttrMultiProcessorCount, d));
  CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&perCu, kernel, threads, 0));
  return (unsigned)(std::max(1, perCu) * cus);
}
inline bool aligned(const void* p, size_t to) { return reinterpret_cast<uintptr_t>(p) % to == 0; }
inline bool planeOk(int n, int np, size_t cs) {
  return deviceOk() && n > 0 && np % 8 == 0 && np >= n && cs == (size_t)np * np && cs <= UINT_MAX;
}
// The input stage. xn: scratch of cs x C halves (the LN'd rows). False (nothing launched) where the sizes are outside
// the kernels' range. With tr, a and b are written transposed in each channel (PlaneT), t2 as without.
inline bool triInRun(const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const half* wpg,
                     const half* wg, half* a, half* b, half* t2, half* xn, int n, int np, size_t cs, bool tr = false) {
  if (!planeOk(n, np, cs) || !aligned(pair, 16) || !aligned(lnScale, 16) || !aligned(lnOffset, 16) || !aligned(xn, 16) ||
      !aligned(a, 8) || !aligned(b, 8) || !aligned(t2, 8))
    return false;
  const _Float16* pk = packed<IN_PACKED>(wpg, wg);
  const unsigned rows = (unsigned)cs, blocks = (unsigned)(cs / 16);
  _Float16* x = reinterpret_cast<_Float16*>(xn);
  auto launch = [&](auto pl) {
    using PL = decltype(pl);
    lnK<<<std::min((rows + LN_ROWS - 1) / LN_ROWS, LN_MAX_GROUPS), LN_THREADS, 0, STREAM>>>(pair, pl, lnScale, lnOffset, x,
                                                                                         rows);
    constexpr int GPW = 2, NW = 4, SPLIT = IN_GROUPS / (GPW * NW);
    static const unsigned sets = std::max(1u, residentGroups(projK<IN_ZERO, GPW, NW, PL>, NW * WAVE) / SPLIT);
    const unsigned units = std::min(sets, blocks);
    projK<IN_ZERO, GPW, NW, PL><<<SPLIT * units, NW * WAVE, 0, STREAM>>>(x, mask, pl, pk, reinterpret_cast<_Float16*>(a),
                                                                          reinterpret_cast<_Float16*>(b),
                                                                          reinterpret_cast<_Float16*>(t2));
  };
  if (tr) launch(PlaneT{n, np});
  else launch(Plane{n, np});
  return true;
}
inline bool triOutRun(const float* prod, const float* cnScale, const float* cnOffset, const half* wout, const half* t2,
                      float* pair, int n, int np, size_t cs) {
  if (!planeOk(n, np, cs) || !aligned(prod, 16) || !aligned(t2, 8) || !aligned(pair, 16)) return false;
  const _Float16* pk = packed<OUT_PACKED>(wout, wout);
  const Plane pl{n, np};
  const unsigned tiles = (unsigned)(cs / OUT_ROWS);
  static const unsigned slots = residentGroups(outK<OUT_ZERO>, THREADS);
  outK<OUT_ZERO><<<std::min(slots, tiles), THREADS, 0, STREAM>>>(prod, reinterpret_cast<const _Float16*>(t2), pl, cnScale, cnOffset,
                                                             pk, pair);
  return true;
}
#else
// (a device pass for another target: the launchers are never called there)
template <class... A> inline bool triInRun(A&&...) { return false; }
template <class... A> inline bool triOutRun(A&&...) { return false; }
#endif
}  // namespace mfma256
#undef LF_MFMA256_BUILT
#else
namespace mfma256 {     // (NVIDIA GPUs: never taken)
template <class... A> inline bool triInRun(A&&...) { return false; }
template <class... A> inline bool triOutRun(A&&...) { return false; }
}  // namespace mfma256
#endif
