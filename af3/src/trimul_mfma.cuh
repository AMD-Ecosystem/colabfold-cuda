// Four projection kernels of the pair stack's triangle layers at C = 128 on CDNA's matrix cores in their own operand
// layouts, where elsewhere they run on the mma.sync fragment layouts (mfma.cuh), whose gathers cost most of their time:
//   triInK, the triangle multiplication's input stage (fusedtriangle.cuh's triInK contract): a, b = projection *
//     sigmoid(gate) * mask, written channel-major over the padded plane, and the gating linear t2 row-major;
//   gridInK, the triangle attention's input projection (gridInK's contract there, its AF3 form): q, k, v and the gate,
//     row-major, for a window of the call's rows, and with `bias` the pair bias of every row in the attention's layout;
//   triOutK, the triangle multiplication's output stage (triOutPK's contract): pair += (LN(prod) Wout) * sigmoid(t2);
//   gridOutK, the triangle attention's output projection (gridOutK's contract there): pair += gathered Wout (+ bias);
//   triInBiasK and triOutBiasK, the two triangle multiplication stages with AlphaFold 2's biases.
// triOutK and gridOutK are described where they are defined; the rest of this comment is about the first two.
//
// The weights stay in registers. A workgroup is eight wavefronts, each owning five 16-column tiles of the output (5
// tiles x 4 k-blocks of 32 = 80 VGPRs a lane):
//   triInK:  wavefront w has a and b's channels 16w .. 16w + 15 (the projection's a and b columns, then their gates'),
//            and t2's columns 16w .. 16w + 15;
//   gridInK: wavefront w has q/k/v/gate columns 64w .. 64w + 63, and every wavefront the 16-column bias projection.
// The workgroup is persistent: it loads its weights once, then takes tiles of ROWS rows. For each tile all 512 threads
// LayerNorm the rows into LDS (f16, rows padded to 272 bytes so that the MFMA operand reads are conflict-free); then
// every wavefront multiplies each 16-row block by its tiles. The next tile's rows are loaded into registers while the
// current tile is multiplied.
//
// With v_mfma_f32_16x16x32_f16 a lane (p, g) (p = lane & 15, g = lane >> 4) holds A[p][8g .. 8g + 7] and
// B[8g .. 8g + 7][p], and D[4g + i][p]. The LN'd rows serve as either operand from the same registers (A = X, or B =
// X^T), and so do the packed weights (B = W, or A = W^T), so the product's orientation is picked per output:
//   D = X W:        lane (p, g) has rows 4g .. 4g + 3 of column p - a and b (channel-major: one 8-byte store a channel)
//                   and the bias (head-major);
//   D^T = W^T X^T:  lane (p, g) has columns 4g .. 4g + 3 of row p - t2 and q/k/v/gate (row-major: 8 bytes a row).
// The numerics are the kernels' they replace: the LayerNorm in f32 rounded to f16, f16 products with f32 accumulation,
// outputs rounded once; the LayerNorm's sums are taken pairwise, and a masked or padding pair's a and b are exactly
// zero whatever its row holds.
#pragma once
#if defined(__HIP__)
#include <climits>
#include <map>
#include <type_traits>

namespace mfmatri {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
#define LF_MFMATRI 2      // v_mfma_f32_16x16x32_f16
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx90a__) || defined(__gfx942__))
#define LF_MFMATRI 1      // v_mfma_f32_16x16x16_f16
#else
#define LF_MFMATRI 0
#endif
// The device passes that hold the kernels: gfx950's and gfx942's (gridInStagedK gfx950's, cf-af3's gridInK gfx942's).
// gfx90a (LF_MFMATRI 1) is left out of the code objects until the kernels have run on its hardware (they pass the
// checks on it in an emulator); the *Ready() functions below are gfx950's and gfx942's alone.
#if !defined(__HIP_DEVICE_COMPILE__) || LF_MFMATRI == 2 || (LF_MFMATRI && defined(__gfx942__))
#define LF_MFMATRI_BUILT 1
#else
#define LF_MFMATRI_BUILT 0
#endif

typedef _Float16 half4v __attribute__((ext_vector_type(4)));
typedef _Float16 half8v __attribute__((ext_vector_type(8)));
typedef float float4v __attribute__((ext_vector_type(4)));

constexpr int WAVE = 64;
constexpr int C = 128;                  // the pair's channels
constexpr int KB = C / 32;              // k-blocks
constexpr int WAVES = 8;
constexpr int THREADS = WAVES * WAVE;
constexpr int TILES = 5;                // a wavefront's 16-column tiles
constexpr int FRAG_HALVES = WAVE * 8;   // one operand, 16 bytes a lane
constexpr int PACKED_HALVES = WAVES * TILES * KB * FRAG_HALVES;
constexpr int LDX = C + 8;              // an LN'd row in LDS, halves
constexpr int LN_LANES = 8;             // threads a row in the LayerNorm, 16 channels each
constexpr int LN_ROWS = THREADS / LN_LANES;
constexpr int GRID_NQ = 4 * C;          // gridInK's q, k, v and gate columns
constexpr int GRID_NB = 16;             // and its bias projection's (heads, padded)

// Rows a tile. Measured on an MI355X (triInK): 64, 128, 192 and 256 rows within 4% of each other at 1208 and 4967
// tokens. 64 keeps the LDS (two buffers of LN'd rows) under the 64 KiB a gfx942 or gfx90a workgroup has.
constexpr int ROWS = 64;
constexpr int ROW_BLOCKS = ROWS / 16;
static_assert(ROWS % LN_ROWS == 0 && ROW_BLOCKS <= WAVES, "a tile is whole LayerNorm passes, a bias block a wavefront");

// c + A (16 x 32) B (32 x 16) with each lane's eight k slots as above. Where the 32-deep instruction is missing, two
// 16-deep ones take slots 0-3 and 4-7: a lane's A slot still meets the same B slot, so the sum is the same up to the
// order of the f32 additions.
__device__ __forceinline__ float4v mma(half8v a, half8v b, float4v c) {
#if LF_MFMATRI == 2
  return __builtin_amdgcn_mfma_f32_16x16x32_f16(a, b, c, 0, 0, 0);
#elif LF_MFMATRI == 1
  const half4v alo = __builtin_shufflevector(a, a, 0, 1, 2, 3), ahi = __builtin_shufflevector(a, a, 4, 5, 6, 7);
  const half4v blo = __builtin_shufflevector(b, b, 0, 1, 2, 3), bhi = __builtin_shufflevector(b, b, 4, 5, 6, 7);
  c = __builtin_amdgcn_mfma_f32_16x16x16f16(alo, blo, c, 0, 0, 0);
  return __builtin_amdgcn_mfma_f32_16x16x16f16(ahi, bhi, c, 0, 0, 0);
#else
  return c;   // (not instantiated for any other target: the launchers run on CDNA only)
#endif
}
// c + A B with the product taken from zero and added to c in f32. Measured on an MI355X, an f16 MFMA does not return
// the exact sum of its products and C rounded once: sixteen products of 1/16 ulp each added to C = 1 leave it 1, and
// 1 + 2^-24 + 2^-30 comes out 1 (the last bit lost, then rounded as a tie). With a running sum in C the products lose
// such bits against it; from zero, then one f32 add, the K = 128 dot product's error was 0.79 times as large. Used
// where the accumulation shows at the output, an f32 pair's update (triOutK, gridOutK); where the output is bf16 or
// f16 (triInK, gridInK) its rounding hides the difference, and the products accumulate through C.
__device__ __forceinline__ float4v mmaAdd(half8v a, half8v b, float4v c) {
  const float4v zero = {};
#if LF_MFMATRI == 1   // (each 16-deep half from zero too: chained, the emulated gfx942 measured 1.09 times the error;
                      // the halves summed before c: added to c one at a time, an MI300X's f32-pair gridOutK update
                      // measured up to 1.15 times the replaced kernel's error on small inputs, summed first 0.97)
  const half4v alo = __builtin_shufflevector(a, a, 0, 1, 2, 3), ahi = __builtin_shufflevector(a, a, 4, 5, 6, 7);
  const half4v blo = __builtin_shufflevector(b, b, 0, 1, 2, 3), bhi = __builtin_shufflevector(b, b, 4, 5, 6, 7);
  return c + (__builtin_amdgcn_mfma_f32_16x16x16f16(alo, blo, zero, 0, 0, 0) +
              __builtin_amdgcn_mfma_f32_16x16x16f16(ahi, bhi, zero, 0, 0, 0));
#else
  return c + mma(a, b, zero);
#endif
}

// Packed weights, [wavefront][tile][k-block][lane][8]: lane (p, g) of tile t, k-block kb holds W[32 kb + 8g + s][column
// p of the tile], s = 0 .. 7. Where that comes from, as an index into the first weight followed by the second:
//   triInK:  Wpg ([C][4C]) then Wg ([C][C]); tiles 0, 1 the projection's a and b columns of channel 16w + p, 2, 3 their
//            gates', 4 Wg's column 16w + p;
//   gridInK: Wq ([C][4C]) then Wb ([C][16]); tiles 0-3 Wq's column 64w + 16t + p, 4 Wb's column p;
//   triOutK: Wout ([C][C]); tile 0 its column 16w + p (the others unused).
enum Kind { TRI_IN, GRID_IN, TRI_OUT };
__host__ __device__ inline size_t fragSource(Kind kind, int w, int t, int k, int p) {
  if (kind == TRI_OUT) return (size_t)k * C + 16 * w + p;
  if (kind == GRID_IN) return t == 4 ? (size_t)4 * C * C + (size_t)k * GRID_NB + p : (size_t)k * GRID_NQ + 64 * w + 16 * t + p;
  const int ch = 16 * w + p;
  if (t == 4) return (size_t)4 * C * C + (size_t)k * C + ch;
  return (size_t)k * 4 * C + (t >> 1) * 2 * C + 2 * ch + (t & 1);
}
template <Kind KIND>
__global__ void packWeightsK(const _Float16* __restrict__ w0, const _Float16* __restrict__ w1, _Float16* __restrict__ packed) {
  for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < PACKED_HALVES; e += gridDim.x * blockDim.x) {
    const int s = e % 8, lane = e / 8 % WAVE, f = e / FRAG_HALVES, kb = f % KB, t = f / KB % TILES, w = f / KB / TILES;
    const int k = 32 * kb + 8 * (lane >> 4) + s, p = lane & 15;
    const size_t src = fragSource(KIND, w, t, k, p);
    packed[e] = src < (size_t)4 * C * C ? w0[src] : w1[src - (size_t)4 * C * C];
  }
}
__device__ __forceinline__ void loadWeights(const _Float16* packed, half8v (&w)[TILES][KB]) {
  const int lane = threadIdx.x & (WAVE - 1), wave = threadIdx.x / WAVE;
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
#pragma unroll
    for (int kb = 0; kb < KB; ++kb)
      w[t][kb] = *reinterpret_cast<const half8v*>(packed + ((wave * TILES + t) * KB + kb) * FRAG_HALVES + lane * 8);
  }
}

// A thread's 16 channels of one row as stored (bf16 or f32), 32-byte aligned; the representation copies are
// constant-size memcpys, which compile to vector loads
template <class PT>
struct Slice16;
template <>
struct Slice16<__hip_bfloat16> {
  uint32_t words[8] = {};   // two bf16 each, the lower channel in the low half
  __device__ void load(const void* p) { __builtin_memcpy(words, __builtin_assume_aligned(p, 16), sizeof(words)); }
  __device__ float at(int i) const {
    const uint32_t w = words[i >> 1];
    return __uint_as_float(i & 1 ? w & 0xffff0000u : w << 16);
  }
};
template <>
struct Slice16<float> {
  float values[16] = {};
  __device__ void load(const void* p) { __builtin_memcpy(values, __builtin_assume_aligned(p, 16), sizeof(values)); }
  __device__ float at(int i) const { return values[i]; }
};

// The sum of N values as a binary tree, and then over the row's LN_LANES lanes the same way: a row of equal values then
// has an exact mean, so its deviations are exactly 0 and the LayerNorm gives the offset
template <int N>
__device__ __forceinline__ float pairwiseSum(const float (&v)[N]) {
  float t[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) t[i] = v[2 * i] + v[2 * i + 1];
  if constexpr (N == 2) {
    return t[0];
  } else {
    return pairwiseSum(t);
  }
}
__device__ __forceinline__ float sumOverRow(float v) {
#pragma unroll
  for (int o = 1; o < LN_LANES; o <<= 1) v += __shfl_xor(v, o);
  return v;
}
__device__ __forceinline__ float sigmoid(float v) { return __builtin_amdgcn_rcpf(1.f + __expf(-v)); }

// Row maps: row q of the kernel's rows -> its pair's index in the pair (and the mask), or -1 for none. 32-bit: the
// launchers check the sizes.
struct Plane {        // triInK: the padded plane, q = i * np + j
  int n, np;
  __device__ int pairOf(unsigned q) const {
    const unsigned i = q / (unsigned)np, j = q - i * (unsigned)np;
    return i < (unsigned)n && j < (unsigned)n ? (int)(i * (unsigned)n + j) : -1;
  }
  __device__ unsigned t2Row(unsigned q) const { return q; }
};
// triInK's plane transposed: q = j * np + i reads pair (i, j), and t2 keeps Plane's rows, so a and b are written as
// the transposes of Plane's
struct PlaneT {
  int n, np;
  __device__ int pairOf(unsigned q) const {
    const unsigned j = q / (unsigned)np, i = q - j * (unsigned)np;
    return i < (unsigned)n && j < (unsigned)n ? (int)(i * (unsigned)n + j) : -1;
  }
  __device__ unsigned t2Row(unsigned q) const {
    const unsigned j = q / (unsigned)np, i = q - j * (unsigned)np;
    return i * (unsigned)np + j;
  }
};
struct GridRows {     // gridInK: Q = q0 + q = r * n + s reads pair (r, s), or (s, r) when tr
  int n;
  unsigned q0, rows;
  bool tr;
  __device__ int pairOf(unsigned q) const {
    if (q >= rows) return -1;
    const unsigned Q = q0 + q, r = Q / (unsigned)n, s = Q - r * (unsigned)n;
    return (int)(tr ? s * (unsigned)n + r : Q);
  }
};

// The LayerNorm's scale and offset of this thread's 16 channels
struct LnParams {
  float sc[16], of[16];
  __device__ void load(const float* lnScale, const float* lnOffset) {
    const int c0 = 16 * (threadIdx.x % LN_LANES);
#pragma unroll
    for (int i = 0; i < 16; ++i) { sc[i] = lnScale[c0 + i]; of[i] = lnOffset[c0 + i]; }
  }
};
// The rows of a tile that this thread loads and normalizes: rows LN_ROWS r + (thread / LN_LANES), channels 16 (thread %
// LN_LANES) ..
template <class PT, class RowMap, int TILE_ROWS = ROWS>
struct TileRows {
  static constexpr int PER = TILE_ROWS / LN_ROWS;
  Slice16<PT> raw[PER];
  __device__ void load(const PT* pair, const RowMap& rm, unsigned q0) {
    const int r0 = threadIdx.x / LN_LANES, c0 = 16 * (threadIdx.x % LN_LANES);
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      const int pr = rm.pairOf(q0 + LN_ROWS * k + r0);
      raw[k] = Slice16<PT>{};
      if (pr >= 0) raw[k].load(pair + (size_t)pr * C + c0);
    }
  }
  // the LayerNorm in f32, as lnRowsToShared (exact two-pass variance), rounded to f16 into xs; where ms is given, each
  // row's mask (0 for padding) into it
  __device__ void normalize(const LnParams& ln, const float* mask, const RowMap& rm, unsigned q0, _Float16* xs,
                            float* ms) const {
    const int r0 = threadIdx.x / LN_LANES, l = threadIdx.x % LN_LANES;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      const int row = LN_ROWS * k + r0;
      float v[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = raw[k].at(i);
      const float mean = sumOverRow(pairwiseSum(v)) / C;
      float d[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) d[i] = (v[i] - mean) * (v[i] - mean);
      const float inv = rsqrtf(sumOverRow(pairwiseSum(d)) / C + 1e-5f);
      half8v o[2];
#pragma unroll
      for (int i = 0; i < 16; ++i) o[i >> 3][i & 7] = (_Float16)((v[i] - mean) * inv * ln.sc[i] + ln.of[i]);
      half8v* dst = reinterpret_cast<half8v*>(xs + row * LDX + 16 * l);
      dst[0] = o[0]; dst[1] = o[1];
      if (ms && l == 0) {
        const int pr = rm.pairOf(q0 + row);
        ms[row] = pr < 0 ? 0.f : mask ? mask[pr] : 1.f;
      }
    }
  }
};
// A 16-row block's LN'd rows as operands (k-block kb: channels 32 kb + 8g .. of row p)
__device__ __forceinline__ void blockOperands(const _Float16* xs, int rb, half8v (&x)[KB]) {
  const int lane = threadIdx.x & (WAVE - 1), p = lane & 15, g = lane >> 4;
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) x[kb] = *reinterpret_cast<const half8v*>(xs + (16 * rb + p) * LDX + 32 * kb + 8 * g);
}

__device__ __forceinline__ uint32_t packBf16(float lo, float hi) {
  const __hip_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  uint32_t w;
  static_assert(sizeof(h) == sizeof(w), "a bf16 pair is one word");
  __builtin_memcpy(&w, &h, sizeof(w));
  return w;
}
__device__ __forceinline__ uint32_t packF16(float lo, float hi) {
  typedef _Float16 half2v __attribute__((ext_vector_type(2)));
  const half2v h = {(_Float16)lo, (_Float16)hi};
  uint32_t w;
  static_assert(sizeof(h) == sizeof(w), "an f16 pair is one word");
  __builtin_memcpy(&w, &h, sizeof(w));
  return w;
}
// a and b as the contraction takes them: bf16, or f16 (AlphaFold 2's f16 operands into an f32 product)
template <class AT>
__device__ __forceinline__ uint32_t packOperand(float lo, float hi) {
  if constexpr (std::is_same_v<AT, _Float16>) {
    return packF16(lo, hi);
  } else {
    return packBf16(lo, hi);
  }
}
// two packed words to 8-byte-aligned memory
__device__ __forceinline__ void store2(void* p, uint32_t lo, uint32_t hi) {
  const uint32_t w[2] = {lo, hi};
  __builtin_memcpy(__builtin_assume_aligned(p, 8), w, sizeof(w));
}
// four floats from 16-byte-aligned memory
__device__ __forceinline__ void load4f(float (&v)[4], const float* p) {
  __builtin_memcpy(v, __builtin_assume_aligned(p, 16), sizeof(v));
}
// a masked (or padding) pair's a and b are exactly zero, whatever its row holds
__device__ __forceinline__ float gated(float p, float g, float m) { return m == 0.f ? 0.f : p * sigmoid(g) * m; }

// triInK's biases (AlphaFold 2's; AF3 has none) for this lane: the projection's and the gate's of its channel's a and b
// (tiles 0-3, one column a lane) and the gating linear's of its four t2 columns. bias is [5C] in Wpg's column order,
// then the gating linear's [C].
struct TriInBias {
  float ab[4] = {}, t2[4] = {};
  __device__ void load(const float* bias) {
    const int lane = threadIdx.x & (WAVE - 1), p = lane & 15, g = lane >> 4, wave = threadIdx.x / WAVE;
    const int ch = 16 * wave + p;
#pragma unroll
    for (int t = 0; t < 4; ++t) ab[t] = bias[(t >> 1) * 2 * C + 2 * ch + (t & 1)];
    load4f(t2, bias + 4 * C + 16 * wave + 4 * g);
  }
};

// triInK's 16-row block for this wavefront: its five tiles' products (plus their biases, with BIAS) and their stores
template <bool BIAS, class PL, class AT>
__device__ __forceinline__ void triInBlock(const PL& pl, const half8v (&w)[TILES][KB], const TriInBias& bv,
                                           const _Float16* xs, const float* ms, int rb, unsigned q0, size_t cs,
                                           AT* a, AT* b, _Float16* t2) {
  const int lane = threadIdx.x & (WAVE - 1), p = lane & 15, g = lane >> 4, wave = threadIdx.x / WAVE;
  half8v x[KB];
  blockOperands(xs, rb, x);
  float4v acc[TILES] = {};
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) {
#pragma unroll
    for (int t = 0; t < 4; ++t) acc[t] = mma(x[kb], w[t][kb], acc[t]);
    acc[4] = mma(w[4][kb], x[kb], acc[4]);
  }
  if constexpr (BIAS) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int t = 0; t < 4; ++t) acc[t][i] += bv.ab[t];
      acc[4][i] += bv.t2[i];
    }
  }
  float mv[4];
  load4f(mv, ms + 16 * rb + 4 * g);
  float va[4], vb[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) { va[i] = gated(acc[0][i], acc[2][i], mv[i]); vb[i] = gated(acc[1][i], acc[3][i], mv[i]); }
  const size_t at = (size_t)(16 * wave + p) * cs + q0 + 16 * rb + 4 * g;
  store2(a + at, packOperand<AT>(va[0], va[1]), packOperand<AT>(va[2], va[3]));
  store2(b + at, packOperand<AT>(vb[0], vb[1]), packOperand<AT>(vb[2], vb[3]));
  store2(t2 + (size_t)pl.t2Row(q0 + 16 * rb + p) * C + 16 * wave + 4 * g, packF16(acc[4][0], acc[4][1]),
         packF16(acc[4][2], acc[4][3]));
}

// triInK's body, a macro so that AF3's triInK compiles to the code it had before triInBiasK (whose name and
// parameters a template parameter would change); the kernel defines BIAS and bias
#define MFMATRI_TRI_IN_BODY \
  __shared__ alignas(16) _Float16 xs[2][ROWS * LDX];   /* (read and written 16 bytes at a time) */                                \
  __shared__ alignas(16) float ms[2][ROWS];                                                                                       \
  const size_t cs = (size_t)pl.np * pl.np;                                                                                        \
  const unsigned tiles = (unsigned)((cs + ROWS - 1) / ROWS);                                                                      \
  half8v w[TILES][KB];                                                                                                            \
  loadWeights(packed, w);                                                                                                         \
  TriInBias bv;                                                                                                                   \
  if constexpr (BIAS) bv.load(bias);                                                                                              \
  LnParams ln;                                                                                                                    \
  ln.load(lnScale, lnOffset);                                                                                                     \
  TileRows<PT, PL> rows;                                                                                                          \
  unsigned tile = blockIdx.x;                                                                                                     \
  if (tile < tiles) rows.load(pair, pl, tile * ROWS);                                                                             \
  for (int buf = 0; tile < tiles; tile += gridDim.x, buf ^= 1) {                                                                  \
    const unsigned q0 = tile * ROWS;                                                                                              \
    rows.normalize(ln, mask, pl, q0, xs[buf], ms[buf]);                                                                           \
    /* (the buffer written here was last read before the previous tile's barrier) */                                              \
    if (tile + gridDim.x < tiles) rows.load(pair, pl, (tile + gridDim.x) * ROWS);                                                 \
    __syncthreads();                                                                                                              \
_Pragma("unroll 1")                                                                                                               \
    for (int rb = 0; rb < ROW_BLOCKS && q0 + 16 * rb < cs; ++rb) triInBlock<BIAS, PL>(pl, w, bv, xs[buf], ms[buf], rb, q0, cs, a, b, t2); \
  }                                                                                                                               \

template <class PT, class PL = Plane>
__global__ void __launch_bounds__(THREADS) triInK(const PT* __restrict__ pair, const float* __restrict__ mask, PL pl,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const _Float16* __restrict__ packed,
    __hip_bfloat16* __restrict__ a, __hip_bfloat16* __restrict__ b, _Float16* __restrict__ t2) {
  constexpr bool BIAS = false;
  const float* bias = nullptr;
  MFMATRI_TRI_IN_BODY
}
// triInK with AlphaFold 2's biases: bias [5C] as triInRaw takes it (TriInBias), and a and b in AT, bf16 or f16
template <class PT, class PL, class AT>
__global__ void __launch_bounds__(THREADS) triInBiasK(const PT* __restrict__ pair, const float* __restrict__ mask, PL pl,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const _Float16* __restrict__ packed,
    AT* __restrict__ a, AT* __restrict__ b, _Float16* __restrict__ t2,
    const float* __restrict__ bias) {
  constexpr bool BIAS = true;
  MFMATRI_TRI_IN_BODY
}
#undef MFMATRI_TRI_IN_BODY

// gridInK's outputs: q, k, v and gate for the window [wlo, wlo + wRows) of the rows, out[(q - wlo)][4C], the gate's
// bias qb ([C]) on its columns; and where bias, every row's bias at bias[h][i][jj] (see gridBlock)
struct GridOut {
  _Float16* out;
  const float* qb;
  unsigned wlo, wRows;
  _Float16* bias;
  int heads, stride;
  bool swap;
};
constexpr float LOG2E_F = 1.4426950408889634f;

// gridBlock's bias projection: row Q = r n + s writes bias[h][i][jj], (i, jj) = (r, s) when swap == tr, else (s, r). A
// macro, shared with gridBlockStaged, so that gridBlock keeps the code it had.
#define MFMATRI_GRID_BIAS \
  if (biasHere) {                                                                           \
    float4v acc = {};                                                                       \
_Pragma("unroll")                                                                           \
    for (int kb = 0; kb < KB; ++kb) acc = mma(x[kb], w[4][kb], acc);                        \
    if (p < go.heads) {                                                                     \
_Pragma("unroll")                                                                           \
      for (int i = 0; i < 4; ++i) {                                                         \
        const unsigned q = qb0 + 4 * g + i;                                                 \
        if (q >= rm.rows) break;                                                            \
        const unsigned Q = rm.q0 + q, r = Q / (unsigned)rm.n, s = Q - r * (unsigned)rm.n;   \
        const bool same = go.swap == rm.tr;                                                 \
        const size_t at = ((size_t)p * rm.n + (same ? r : s)) * go.stride + (same ? s : r); \
        go.bias[at] = (_Float16)(LOG2E_F * acc[i]);                                         \
      }                                                                                     \
    }                                                                                       \
  }                                                                                         \

// gridInK's 16-row block for this wavefront: its four q/k/v/gate tiles where the block meets the window, and where
// there is a bias and this wavefront takes the block's bias, the bias projection
__device__ __forceinline__ void gridBlock(const half8v (&w)[TILES][KB], const float (&qbv)[4][4], const _Float16* xs, int rb,
                                          unsigned q0, const GridRows& rm, const GridOut& go) {
  const int lane = threadIdx.x & (WAVE - 1), p = lane & 15, g = lane >> 4, wave = threadIdx.x / WAVE;
  const unsigned qb0 = q0 + 16 * rb;                     // the block's first row
  const bool inWindow = qb0 < go.wlo + go.wRows && qb0 + 16 > go.wlo;
  const bool biasHere = go.bias && wave == (rb + WAVES - ROW_BLOCKS) % WAVES;
  if (!inWindow && !biasHere) return;
  half8v x[KB];
  blockOperands(xs, rb, x);
  if (inWindow) {
    float4v acc[4] = {};
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
#pragma unroll
      for (int t = 0; t < 4; ++t) acc[t] = mma(w[t][kb], x[kb], acc[t]);
    }
    const unsigned q = qb0 + p;
    if (q >= go.wlo && q - go.wlo < go.wRows) {
      _Float16* dst = go.out + (size_t)(q - go.wlo) * GRID_NQ + 64 * wave + 4 * g;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const float* b = qbv[t];
        store2(dst + 16 * t, packF16(acc[t][0] + b[0], acc[t][1] + b[1]), packF16(acc[t][2] + b[2], acc[t][3] + b[3]));
      }
    }
  }
  MFMATRI_GRID_BIAS
}

// gridInK's body, a macro so that gridInK keeps the code it had beside gridInStagedK: tiles of TILE rows, BLOCKS
// 16-row blocks, the block's work __VA_ARGS__
#define MFMATRI_GRID_IN_BODY(TILE, BLOCKS, ...) \
  __shared__ alignas(16) _Float16 xs[2][TILE * LDX];   /* (read and written 16 bytes at a time) */                         \
  const unsigned tiles = (rm.rows + TILE - 1) / TILE;                                                                      \
  /* tiles of rows this call does nothing for beyond the LayerNorm: none have q/k/v/gate (outside the window) and there */ \
  /* is no bias to make; skipped (the window is whole tiles' range [first, last)) */                                       \
  const unsigned first = go.bias ? 0 : go.wlo / TILE, last = go.bias ? tiles : (go.wlo + go.wRows + TILE - 1) / TILE;      \
  half8v w[TILES][KB];                                                                                                     \
  loadWeights(packed, w);                                                                                                  \
  float qbv[4][4] = {};                                                                                                    \
  {                                                                                                                        \
    const int wave = threadIdx.x / WAVE, g = (threadIdx.x & (WAVE - 1)) >> 4;                                              \
_Pragma("unroll")                                                                                                          \
    for (int t = 0; t < 4; ++t) {                                                                                          \
      const int c = 64 * wave + 16 * t + 4 * g;                                                                            \
      if (go.qb && c >= 3 * C) load4f(qbv[t], go.qb + (c - 3 * C));                                                        \
    }                                                                                                                      \
  }                                                                                                                        \
  LnParams ln;                                                                                                             \
  ln.load(lnScale, lnOffset);                                                                                              \
  TileRows<PT, GridRows, TILE> rows;                                                                                       \
  unsigned tile = first + blockIdx.x;                                                                                      \
  if (tile < last) rows.load(pair, rm, tile * TILE);                                                                       \
  for (int buf = 0; tile < last; tile += gridDim.x, buf ^= 1) {                                                            \
    const unsigned q0 = tile * TILE;                                                                                       \
    rows.normalize(ln, nullptr, rm, q0, xs[buf], nullptr);                                                                 \
    if (tile + gridDim.x < last) rows.load(pair, rm, (tile + gridDim.x) * TILE);                                           \
    __syncthreads();                                                                                                       \
_Pragma("unroll 1")                                                                                                        \
    for (int rb = 0; rb < BLOCKS && q0 + 16 * rb < rm.rows; ++rb) __VA_ARGS__;                                             \
  }                                                                                                                        \

template <class PT>
__global__ void __launch_bounds__(THREADS) gridInK(const PT* __restrict__ pair, GridRows rm, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const _Float16* __restrict__ packed, GridOut go) {
  MFMATRI_GRID_IN_BODY(ROWS, ROW_BLOCKS, gridBlock(w, qbv, xs[buf], rb, q0, rm, go))
}

// gridInK's form for cf-af3 alone (af3.cu defines MFMATRI_GRID_IN_STAGED, so cf-af2's and cf-ef2's code objects keep
// gridInK as it was): the same arithmetic, faster on an MI355X in two ways.
//   - Tiles of GRID_ROWS = 128 rows, so that twice the loads are in flight a CU: 0.84 times gridInK's time a direction
//     at 4967 tokens, 0.90 at 1208 (256 rows: 0.83 and 0.89).
//   - The q/k/v/gate stores: a wavefront's 16 rows x 64 columns are turned through LDS, so that each store writes 128
//     contiguous bytes of eight rows where the products' layout gives 8 bytes a row: a further 0.80 at 4967 and 0.78 at
//     1208.
// 88 KiB of LDS a workgroup, which only gfx950 has: gfx942's 64 KiB takes gridInK (gridInRun).
#if defined(MFMATRI_GRID_IN_STAGED)
constexpr int GRID_ROWS = 128;
constexpr int GRID_ROW_BLOCKS = GRID_ROWS / 16;
static_assert(GRID_ROWS % LN_ROWS == 0 && GRID_ROW_BLOCKS <= WAVES, "as ROWS");
constexpr int LDO = 64 + 8;             // a row of a wavefront's staged q/k/v/gate columns, halves (16-byte rows)

// orders this wavefront's LDS accesses on either side of it (its lanes exchange values through LDS)
__device__ __forceinline__ void waveLdsBarrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
// gridBlock with the q/k/v/gate stores turned through stage (this wavefront's 16 x LDO halves)
__device__ __forceinline__ void gridBlockStaged(const half8v (&w)[TILES][KB], const float (&qbv)[4][4], const _Float16* xs,
                                                int rb, unsigned q0, const GridRows& rm, const GridOut& go, _Float16* stage) {
  const int lane = threadIdx.x & (WAVE - 1), p = lane & 15, g = lane >> 4, wave = threadIdx.x / WAVE;
  const unsigned qb0 = q0 + 16 * rb;                     // the block's first row
  const bool inWindow = qb0 < go.wlo + go.wRows && qb0 + 16 > go.wlo;
  const bool biasHere = go.bias && wave == (rb + WAVES - GRID_ROW_BLOCKS) % WAVES;
  if (!inWindow && !biasHere) return;
  half8v x[KB];
  blockOperands(xs, rb, x);
  if (inWindow) {
    float4v acc[4] = {};
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
#pragma unroll
      for (int t = 0; t < 4; ++t) acc[t] = mma(w[t][kb], x[kb], acc[t]);
    }
    waveLdsBarrier();     // (the previous block's reads of stage are before these writes)
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const float* b = qbv[t];
      store2(stage + p * LDO + 16 * t + 4 * g, packF16(acc[t][0] + b[0], acc[t][1] + b[1]),
             packF16(acc[t][2] + b[2], acc[t][3] + b[3]));
    }
    waveLdsBarrier();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = 8 * h + (lane >> 3), c = 8 * (lane & 7);
      uint32_t v[4];
      __builtin_memcpy(v, __builtin_assume_aligned(stage + r * LDO + c, 16), sizeof(v));
      const unsigned q = qb0 + r;
      if (q >= go.wlo && q - go.wlo < go.wRows)
        __builtin_memcpy(__builtin_assume_aligned(go.out + (size_t)(q - go.wlo) * GRID_NQ + 64 * wave + c, 16), v, sizeof(v));
    }
  }
  MFMATRI_GRID_BIAS
}
template <class PT>
__global__ void __launch_bounds__(THREADS) gridInStagedK(const PT* __restrict__ pair, GridRows rm,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const _Float16* __restrict__ packed, GridOut go) {
  __shared__ alignas(16) _Float16 ostage[WAVES][16 * LDO];
  MFMATRI_GRID_IN_BODY(GRID_ROWS, GRID_ROW_BLOCKS,
                       gridBlockStaged(w, qbv, xs[buf], rb, q0, rm, go, ostage[threadIdx.x / WAVE]))
}
#endif
#undef MFMATRI_GRID_IN_BODY
#undef MFMATRI_GRID_BIAS

// triOutK: pair += (LN(prod) Wout) * sigmoid(t2) over the padded plane's real pairs, prod channel-major [C][np^2] bf16,
// t2 row-major f16, the pair bf16 or f32. Wavefront w holds Wout's columns 16w .. 16w + 15 (16 VGPRs). A tile's
// product is read a channel's 64 rows (128 bytes) at a time and turned to rows through LDS as f32 (rows of 129 words:
// the writes, 16 channels x 4 row groups a wavefront, and the LayerNorm's reads both spread over the banks), then
// LayerNorm'd into the operand rows as triInK's are. The output is D^T = W^T X^T: lane (p, g) has the four channels
// 16w + 4g .. of row p, so the gate, the pair and the store are 8 bytes a lane (16 for an f32 pair).
constexpr int LDR = C + 1;              // a product row in LDS, f32 words
constexpr int OUT_ROWS = 64;            // rows a tile: the plane is whole tiles of 64
static_assert(OUT_ROWS == LN_ROWS && OUT_ROWS == 16 * (THREADS / C), "a thread loads 16 rows of one channel");

template <class PT>
struct Pair4;
template <>
struct Pair4<__hip_bfloat16> {
  uint32_t words[2] = {};   // two bf16 each, the lower channel in the low half
  __device__ void load(const void* p) { __builtin_memcpy(words, __builtin_assume_aligned(p, 8), sizeof(words)); }
  __device__ float at(int i) const {
    const uint32_t w = words[i >> 1];
    return __uint_as_float(i & 1 ? w & 0xffff0000u : w << 16);
  }
  __device__ static void store(void* p, const float (&v)[4]) { store2(p, packBf16(v[0], v[1]), packBf16(v[2], v[3])); }
};
template <>
struct Pair4<float> {
  float values[4] = {};
  __device__ void load(const void* p) { load4f(values, static_cast<const float*>(p)); }
  __device__ float at(int i) const { return values[i]; }
  __device__ static void store(void* p, const float (&o)[4]) { __builtin_memcpy(__builtin_assume_aligned(p, 16), o, sizeof(o)); }
};

// triOutK's body, a macro so that AF3's triOutK compiles to the code it had before triOutBiasK (whose name and
// parameters a template parameter would change); the kernel defines BIAS, bias and the product's type TP (bf16, or
// AlphaFold 2's f32)
#define MFMATRI_TRI_OUT_BODY \
  __shared__ float raw[OUT_ROWS * LDR];                                                                            \
  __shared__ alignas(16) _Float16 xs[OUT_ROWS * LDX];   /* (read and written 16 bytes at a time) */                \
  const int lane = threadIdx.x & (WAVE - 1), wave = threadIdx.x / WAVE, p = lane & 15, g = lane >> 4;              \
  const size_t cs = (size_t)pl.np * pl.np;                                                                         \
  const unsigned tiles = (unsigned)(cs / OUT_ROWS);                                                                \
  half8v w[KB];                                                                                                    \
_Pragma("unroll")                                                                                                  \
  for (int kb = 0; kb < KB; ++kb)                                                                                  \
    w[kb] = *reinterpret_cast<const half8v*>(packed + (wave * TILES * KB + kb) * FRAG_HALVES + lane * 8);          \
  LnParams ln;                                                                                                     \
  ln.load(cnScale, cnOffset);                                                                                      \
  /* the output projection's bias of this lane's four columns (AlphaFold 2's; AF3 has none) */                     \
  float ob[4] = {};                                                                                                \
  if constexpr (BIAS) load4f(ob, bias + 16 * wave + 4 * g);                                                        \
  /* this thread's share of a tile's product: channel ch, rows r16 .. r16 + 15 */                                  \
  const int ch = threadIdx.x / 4, r16 = 16 * (threadIdx.x % 4);                                                    \
  const TP* src = prod + (size_t)ch * cs + r16;                                                                    \
  Slice16<TP> next;                                                                                                \
  unsigned tile = blockIdx.x;                                                                                      \
  if (tile < tiles) next.load(src + (size_t)tile * OUT_ROWS);                                                      \
  for (; tile < tiles; tile += gridDim.x) {                                                                        \
    const unsigned q0 = tile * OUT_ROWS;                                                                           \
_Pragma("unroll")                                                                                                  \
    for (int i = 0; i < 16; ++i) raw[(r16 + i) * LDR + ch] = next.at(i);                                           \
    if (tile + gridDim.x < tiles) next.load(src + (size_t)(tile + gridDim.x) * OUT_ROWS);                          \
    __syncthreads();                                                                                               \
    {                                                                                                              \
      /* the centre norm: a thread a row's 16 channels, as TileRows::normalize */                                  \
      const int row = threadIdx.x / LN_LANES, l = threadIdx.x % LN_LANES;                                          \
      float v[16];                                                                                                 \
_Pragma("unroll")                                                                                                  \
      for (int i = 0; i < 16; ++i) v[i] = raw[row * LDR + 16 * l + i];                                             \
      const float mean = sumOverRow(pairwiseSum(v)) / C;                                                           \
      float d[16];                                                                                                 \
_Pragma("unroll")                                                                                                  \
      for (int i = 0; i < 16; ++i) d[i] = (v[i] - mean) * (v[i] - mean);                                           \
      const float inv = rsqrtf(sumOverRow(pairwiseSum(d)) / C + 1e-5f);                                            \
      half8v o[2];                                                                                                 \
_Pragma("unroll")                                                                                                  \
      for (int i = 0; i < 16; ++i) o[i >> 3][i & 7] = (_Float16)((v[i] - mean) * inv * ln.sc[i] + ln.of[i]);       \
      half8v* dst = reinterpret_cast<half8v*>(xs + row * LDX + 16 * l);                                            \
      dst[0] = o[0]; dst[1] = o[1];                                                                                \
    }                                                                                                              \
    __syncthreads();                                                                                               \
    /* the epilogue's operands first, so the products cover their latency */                                       \
    int pr[OUT_ROWS / 16];                                                                                         \
    half4v gate[OUT_ROWS / 16];                                                                                    \
    Pair4<PT> old[OUT_ROWS / 16];                                                                                  \
_Pragma("unroll")                                                                                                  \
    for (int rb = 0; rb < OUT_ROWS / 16; ++rb) {                                                                   \
      const unsigned q = q0 + 16 * rb + p;                                                                         \
      pr[rb] = pl.pairOf(q);                                                                                       \
      if (pr[rb] >= 0) {                                                                                           \
        gate[rb] = *reinterpret_cast<const half4v*>(t2 + (size_t)q * C + 16 * wave + 4 * g);                       \
        old[rb].load(pair + (size_t)pr[rb] * C + 16 * wave + 4 * g);                                               \
      }                                                                                                            \
    }                                                                                                              \
_Pragma("unroll")                                                                                                  \
    for (int rb = 0; rb < OUT_ROWS / 16; ++rb) {                                                                   \
      half8v x[KB];                                                                                                \
      blockOperands(xs, rb, x);                                                                                    \
      float4v acc = {};                                                                                            \
_Pragma("unroll")                                                                                                  \
      for (int kb = 0; kb < KB; ++kb) acc = mmaAdd(w[kb], x[kb], acc);                                             \
      if (pr[rb] < 0) continue;                                                                                    \
      const half4v gt = gate[rb];                                                                                  \
      float o[4];                                                                                                  \
_Pragma("unroll")                                                                                                  \
      for (int i = 0; i < 4; ++i) o[i] = old[rb].at(i) + (BIAS ? acc[i] + ob[i] : acc[i]) * sigmoid((float)gt[i]); \
      Pair4<PT>::store(pair + (size_t)pr[rb] * C + 16 * wave + 4 * g, o);                                          \
    }                                                                                                              \
  }                                                                                                                \

template <class PT>
__global__ void __launch_bounds__(THREADS) triOutK(const __hip_bfloat16* __restrict__ prod, const _Float16* __restrict__ t2,
    Plane pl, const float* __restrict__ cnScale, const float* __restrict__ cnOffset, const _Float16* __restrict__ packed,
    PT* __restrict__ pair) {
  constexpr bool BIAS = false;
  const float* bias = nullptr;
  using TP = __hip_bfloat16;
  MFMATRI_TRI_OUT_BODY
}
// triOutK with AlphaFold 2's output projection bias ([C]), the product bf16 or f32
template <class PT, class TP>
__global__ void __launch_bounds__(THREADS) triOutBiasK(const TP* __restrict__ prod,
    const _Float16* __restrict__ t2, Plane pl, const float* __restrict__ cnScale, const float* __restrict__ cnOffset, const _Float16* __restrict__ packed,
    PT* __restrict__ pair, const float* __restrict__ bias) {
  constexpr bool BIAS = true;
  MFMATRI_TRI_OUT_BODY
}
#undef MFMATRI_TRI_OUT_BODY

// gridOutK: pair[(r, s)] += gathered[q] Wout (+ ob) for a call's rows q (Q = q0 + q = r n + s; the pair (s, r) when tr),
// gathered row-major f16, the pair bf16 or f32. No LayerNorm and no cross-lane work: each wavefront walks 16-row blocks
// on its own with all of Wout in registers (8 tiles, 128 VGPRs), its X^T operands loaded straight from gathered (lane
// (p, g) reads 16 bytes of row p). The output is D^T = W^T X^T, as triOutK's: the residual's read-modify-write is 8
// bytes a lane a tile (16 for an f32 pair). The weights are triOutK's packing (tile w at wavefront slot w).
// The products accumulate through mmaAdd: through the MFMA's own C operand they measured 1.056 times the mma.sync
// form's error on an f32 pair at 4967 tokens, and up to 1.46 times it on single rows; from zero, 0.963 times, for 6%
// to 12% more time.
constexpr int GO_WAVES = 4, GO_THREADS = GO_WAVES * WAVE, GO_TILES = C / 16;

template <class PT>
__global__ void __launch_bounds__(GO_THREADS) gridOutK(const _Float16* __restrict__ gathered, GridRows rm,
    const _Float16* __restrict__ packed, const float* __restrict__ ob, PT* __restrict__ pair) {
  const int lane = threadIdx.x & (WAVE - 1), wave = threadIdx.x / WAVE, p = lane & 15, g = lane >> 4;
  half8v w[GO_TILES][KB];
#pragma unroll
  for (int t = 0; t < GO_TILES; ++t) {
#pragma unroll
    for (int kb = 0; kb < KB; ++kb)
      w[t][kb] = *reinterpret_cast<const half8v*>(packed + (t * TILES * KB + kb) * FRAG_HALVES + lane * 8);
  }
  const unsigned blocks = (rm.rows + 15) / 16, stride = gridDim.x * GO_WAVES;
  for (unsigned b = blockIdx.x * GO_WAVES + wave; b < blocks; b += stride) {
    const unsigned q = 16 * b + p;
    const int pr = rm.pairOf(q);
    half8v x[KB] = {};
    Pair4<PT> old[GO_TILES];
    if (pr >= 0) {
#pragma unroll
      for (int kb = 0; kb < KB; ++kb) x[kb] = *reinterpret_cast<const half8v*>(gathered + (size_t)q * C + 32 * kb + 8 * g);
#pragma unroll
      for (int t = 0; t < GO_TILES; ++t) old[t].load(pair + (size_t)pr * C + 16 * t + 4 * g);
    }
    float4v acc[GO_TILES] = {};
#pragma unroll
    for (int t = 0; t < GO_TILES; ++t) {
#pragma unroll
      for (int kb = 0; kb < KB; ++kb) acc[t] = mmaAdd(w[t][kb], x[kb], acc[t]);
    }
    if (pr < 0) continue;
#pragma unroll
    for (int t = 0; t < GO_TILES; ++t) {
      const int c = 16 * t + 4 * g;
      float bias[4] = {};
      if (ob) load4f(bias, ob + c);
      const float o[4] = {old[t].at(0) + (acc[t][0] + bias[0]), old[t].at(1) + (acc[t][1] + bias[1]),
                          old[t].at(2) + (acc[t][2] + bias[2]), old[t].at(3) + (acc[t][3] + bias[3])};
      Pair4<PT>::store(pair + (size_t)pr * C + c, o);
    }
  }
}

// A weight pair packed for one of the kernels, made once a pair and kept (5 C^2 halves, 160 KiB)
template <Kind KIND>
inline const _Float16* packedWeights(const half* w0, const half* w1) {
  static LF_TLS std::map<std::pair<const half*, const half*>, _Float16*> packs;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& kv : packs) CK(cudaFreeAsync(kv.second, STREAM)); packs.clear(); });
    hooked = true;
  }
  auto it = packs.find({w0, w1});
  if (it != packs.end()) return it->second;
  _Float16* out = reinterpret_cast<_Float16*>(poolAllocT<half>(PACKED_HALVES));
#if LF_MFMATRI_BUILT
  packWeightsK<KIND><<<(PACKED_HALVES + 255) / 256, 256, 0, STREAM>>>(reinterpret_cast<const _Float16*>(w0),
                                                                      reinterpret_cast<const _Float16*>(w1), out);
#endif
  return packs[{w0, w1}] = out;
}
// the workgroups a persistent launch of `kernel` keeps resident on this GPU (a grid of at most these is also what bounds
// a launch's work-items: a few thousand workgroups, whatever the call's rows)
template <class K>
inline unsigned residentGroups(K kernel, int threads = THREADS) {
  int d, cus, perCu = 0;
  CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&cus, cudaDevAttrMultiProcessorCount, d));
  CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&perCu, kernel, threads, 0));
  return (unsigned)(std::max(1, perCu) * cus);
}

// whether this process's GPU is an MI350-series (gfx950) or MI300-series (gfx942) GPU, which takes the launchers below
// unless the command line keeps the kernel they replace (--no-mfma-trimul-in, --no-mfma-grid-in, --no-mfma-trimul-out,
// --no-mfma-grid-out). (See LF_MFMATRI_BUILT.)
inline bool archIs(const char* arch) {
  int d; hipDeviceProp_t p; CK(cudaGetDevice(&d)); CK(hipGetDeviceProperties(&p, d));
  return !strncmp(p.gcnArchName, arch, strlen(arch));
}
inline bool gfx950() { static const bool on = archIs("gfx950"); return on; }
inline bool gfx942() { static const bool on = archIs("gfx942"); return on; }
inline bool triInReady() { return !proc().noMfmaTriIn && (gfx950() || gfx942()); }
inline bool gridInReady() { return !proc().noMfmaGridIn && (gfx950() || gfx942()); }
inline bool triOutReady() { return !proc().noMfmaTriOut && (gfx950() || gfx942()); }
inline bool gridOutReady() { return !proc().noMfmaGridOut && (gfx950() || gfx942()); }
// whether an MI300-series GPU (gfx942) takes both triangle stages below for a padded plane of cs pairs: its 64 KiB of
// LDS fits none of the fused triangle kernels these replace, so a caller there takes these for the two stages together
// (triInRun and triOutRun accept the plane), or the triangle's other path for both
inline bool triBothGfx942(size_t cs) { return gfx942() && triInReady() && triOutReady() && cs + ROWS <= INT_MAX; }
// triInRaw's AF3 form (C 128, bf16 a and b, no biases) on the matrix cores; false where it does not apply. With tr, a
// and b are written transposed in each channel (PlaneT), t2 as without
inline bool triInRun(const float* pair, bool pairBf16, const float* mask, const float* lnScale, const float* lnOffset,
                     const half* wpg, const half* wg, __hip_bfloat16* a, __hip_bfloat16* b, half* t2, int n, int np,
                     size_t cs, bool tr = false) {
  if (n <= 0 || np % 8 || np < n || cs != (size_t)np * np || cs + ROWS > INT_MAX) return false;
  const _Float16* packed = packedWeights<TRI_IN>(wpg, wg);
  const unsigned tiles = (unsigned)((cs + ROWS - 1) / ROWS);
#if LF_MFMATRI_BUILT
  auto launch = [&](auto pl) {
    using PL = decltype(pl);
    static const unsigned slots = residentGroups(triInK<__hip_bfloat16, PL>);
    const unsigned grid = std::min(slots, tiles);
    if (pairBf16)
      triInK<__hip_bfloat16, PL><<<grid, THREADS, 0, STREAM>>>(reinterpret_cast<const __hip_bfloat16*>(pair), mask, pl,
                                                               lnScale, lnOffset, packed, a, b,
                                                               reinterpret_cast<_Float16*>(t2));
    else
      triInK<float, PL><<<grid, THREADS, 0, STREAM>>>(pair, mask, pl, lnScale, lnOffset, packed, a, b,
                                                      reinterpret_cast<_Float16*>(t2));
  };
  if (tr) launch(PlaneT{n, np});
  else launch(Plane{n, np});
#endif
  return true;
}
// ...and its AlphaFold 2 form (triInRaw<bf16, true>: bias [5C] as triInRaw takes it), a and b bf16 or f16 (half)
// (templates, so that the biased kernels are instantiated only where they are called)
template <class PT, class AH>
inline bool triInRunBiased(const PT* pair, const float* mask, const float* lnScale, const float* lnOffset,
                           const half* wpg, const half* wg, const float* bias, AH* a, AH* b,
                           half* t2, int n, int np, size_t cs, bool tr = false) {
  using AT = std::conditional_t<std::is_same_v<AH, half>, _Float16, __hip_bfloat16>;
  if (n <= 0 || np % 8 || np < n || cs != (size_t)np * np || cs + ROWS > INT_MAX || !bias) return false;
  const _Float16* packed = packedWeights<TRI_IN>(wpg, wg);
  const unsigned tiles = (unsigned)((cs + ROWS - 1) / ROWS);
#if LF_MFMATRI_BUILT
  auto launch = [&](auto pl) {
    using PL = decltype(pl);
    static const unsigned slots = residentGroups(triInBiasK<PT, PL, AT>);
    triInBiasK<PT, PL, AT><<<std::min(slots, tiles), THREADS, 0, STREAM>>>(
        pair, mask, pl, lnScale, lnOffset, packed, reinterpret_cast<AT*>(a), reinterpret_cast<AT*>(b),
        reinterpret_cast<_Float16*>(t2), bias);
  };
  if (tr) launch(PlaneT{n, np});
  else launch(Plane{n, np});
#endif
  return true;
}
// gridInRaw's AF3 form (C 128, q/k/v/gate 4C wide, f16 out, no e4m3 outputs) on the matrix cores; gateBias the gate's
// bias ([C], or null); false where it does not apply. An attention with a pair mask (mask non-null) is declined: a masked
// pair's row is projected like any other, and the masked attention still reads its k and v, so a non-finite value there
// would reach real queries; the caller's kernel keeps that case as it was.
inline bool gridInRun(const float* pair, bool pairBf16, const float* mask, const float* lnScale, const float* lnOffset,
                      const half* wq, const float* gateBias, half* out, int n, size_t q0, size_t rows, bool tr,
                      const half* wb, half* bias, int heads, int stride, bool swap, size_t wlo, size_t whi) {
#if defined(MFMATRI_GRID_IN_STAGED)
  const bool staged = !gfx942();     // (an MI300-series GPU: gridInK, gridInStagedK wanting more LDS than it has)
  const int TILE = staged ? GRID_ROWS : ROWS;
#else
  constexpr bool staged = false;
  constexpr int TILE = ROWS;
#endif
  const bool outAligned = !staged || reinterpret_cast<uintptr_t>(out) % 16 == 0;    // (gridBlockStaged's 16-byte stores)
  if (mask || n <= 0 || (size_t)n * n + TILE > INT_MAX || q0 + rows > (size_t)n * n ||
      (bias && (!wb || heads < 1 || heads > GRID_NB)) || !outAligned)
    return false;
  if (rows == 0) return true;
  const size_t wEnd = std::min(whi, rows);
  if (wlo > wEnd) return false;
  const _Float16* packed = packedWeights<GRID_IN>(wq, bias ? wb : wq);
  const GridRows rm{n, (unsigned)q0, (unsigned)rows, tr};
  const GridOut go{reinterpret_cast<_Float16*>(out), gateBias, (unsigned)wlo, (unsigned)(wEnd - wlo),
                   reinterpret_cast<_Float16*>(bias), heads, stride, swap};
  const unsigned tiles = bias ? (unsigned)((rows + TILE - 1) / TILE)
                              : (unsigned)((wEnd + TILE - 1) / TILE - wlo / TILE);
  if (tiles == 0) return true;
#if LF_MFMATRI_BUILT && defined(MFMATRI_GRID_IN_STAGED) && LF_MFMATRI != 1
  if (staged) {
    static const unsigned slots = residentGroups(gridInStagedK<__hip_bfloat16>);
    const unsigned grid = std::min(slots, tiles);
    if (pairBf16)
      gridInStagedK<__hip_bfloat16><<<grid, THREADS, 0, STREAM>>>(reinterpret_cast<const __hip_bfloat16*>(pair), rm,
                                                                  lnScale, lnOffset, packed, go);
    else
      gridInStagedK<float><<<grid, THREADS, 0, STREAM>>>(pair, rm, lnScale, lnOffset, packed, go);
    return true;
  }
#endif
  // (the device passes that launch gridInK: every one built, except gfx950's when cf-af3 stages)
#if LF_MFMATRI_BUILT && (!defined(MFMATRI_GRID_IN_STAGED) || !defined(__HIP_DEVICE_COMPILE__) || LF_MFMATRI == 1)
  static const unsigned slots = residentGroups(gridInK<__hip_bfloat16>);
  const unsigned grid = std::min(slots, tiles);
  if (pairBf16)
    gridInK<__hip_bfloat16><<<grid, THREADS, 0, STREAM>>>(reinterpret_cast<const __hip_bfloat16*>(pair), rm, lnScale, lnOffset,
                                                          packed, go);
  else
    gridInK<float><<<grid, THREADS, 0, STREAM>>>(pair, rm, lnScale, lnOffset, packed, go);
#endif
  return true;
}
// triOutRaw's AF3 form (C 128, a bf16 product, no biases) on the matrix cores; false where it does not apply
inline bool triOutRun(const __hip_bfloat16* prod, const float* cnScale, const float* cnOffset, const half* wout,
                      const half* t2, float* pair, bool pairBf16, int n, int np, size_t cs) {
  if (n <= 0 || np % 8 || np < n || cs != (size_t)np * np || cs > INT_MAX) return false;
  const _Float16* packed = packedWeights<TRI_OUT>(wout, wout);
  const Plane pl{n, np};
  const unsigned tiles = (unsigned)(cs / OUT_ROWS);
#if LF_MFMATRI_BUILT
  static const unsigned slots = residentGroups(triOutK<__hip_bfloat16>);
  const unsigned grid = std::min(slots, tiles);
  const _Float16* gate = reinterpret_cast<const _Float16*>(t2);
  if (pairBf16)
    triOutK<__hip_bfloat16><<<grid, THREADS, 0, STREAM>>>(prod, gate, pl, cnScale, cnOffset, packed,
                                                          reinterpret_cast<__hip_bfloat16*>(pair));
  else
    triOutK<float><<<grid, THREADS, 0, STREAM>>>(prod, gate, pl, cnScale, cnOffset, packed, pair);
#endif
  return true;
}
// ...and its AlphaFold 2 form (triOutRaw<bf16, true>: the output projection's bias [C]), the product bf16 or f32
template <class PT, class TP>
inline bool triOutRunBiased(const TP* prod, const float* cnScale, const float* cnOffset, const half* wout,
                            const float* bias, const half* t2, PT* pair, int n, int np, size_t cs) {
  if (n <= 0 || np % 8 || np < n || cs != (size_t)np * np || cs > INT_MAX || !bias) return false;
  const _Float16* packed = packedWeights<TRI_OUT>(wout, wout);
  const Plane pl{n, np};
  const unsigned tiles = (unsigned)(cs / OUT_ROWS);
#if LF_MFMATRI_BUILT
  static const unsigned slots = residentGroups(triOutBiasK<PT, TP>);
  triOutBiasK<PT, TP><<<std::min(slots, tiles), THREADS, 0, STREAM>>>(
      prod, reinterpret_cast<const _Float16*>(t2), pl, cnScale, cnOffset, packed, pair, bias);
#endif
  return true;
}
// gridOutRaw's C 128 form on the matrix cores (ob the output projection's bias, or null); false where it does not apply
inline bool gridOutRun(const half* gathered, const half* wout, const float* ob, float* pair, bool pairBf16, int n,
                       size_t q0, size_t rows, bool tr) {
  if (n <= 0 || (size_t)n * n > INT_MAX || q0 + rows > (size_t)n * n) return false;
  if (rows == 0) return true;
  const _Float16* packed = packedWeights<TRI_OUT>(wout, wout);
  const GridRows rm{n, (unsigned)q0, (unsigned)rows, tr};
  const unsigned groups = (unsigned)((rows + 15) / 16 / GO_WAVES + 1);
#if LF_MFMATRI_BUILT
  static const unsigned slots = residentGroups(gridOutK<__hip_bfloat16>, GO_THREADS);
  const unsigned grid = std::min(slots, groups);
  const _Float16* g = reinterpret_cast<const _Float16*>(gathered);
  if (pairBf16)
    gridOutK<__hip_bfloat16><<<grid, GO_THREADS, 0, STREAM>>>(g, rm, packed, ob, reinterpret_cast<__hip_bfloat16*>(pair));
  else
    gridOutK<float><<<grid, GO_THREADS, 0, STREAM>>>(g, rm, packed, ob, pair);
#endif
  return true;
}
}  // namespace mfmatri
#else
namespace mfmatri {     // (NVIDIA GPUs: never taken)
inline bool gfx950() { return false; }
inline bool triInReady() { return false; }
inline bool gridInReady() { return false; }
inline bool triOutReady() { return false; }
inline bool gridOutReady() { return false; }
inline bool triBothGfx942(size_t) { return false; }
template <class... A> inline bool triInRun(A&&...) { return false; }
template <class... A> inline bool gridInRun(A&&...) { return false; }
template <class... A> inline bool triOutRun(A&&...) { return false; }
template <class... A> inline bool gridOutRun(A&&...) { return false; }
template <class... A> inline bool triInRunBiased(A&&...) { return false; }
template <class... A> inline bool triOutRunBiased(A&&...) { return false; }
}  // namespace mfmatri
#endif
