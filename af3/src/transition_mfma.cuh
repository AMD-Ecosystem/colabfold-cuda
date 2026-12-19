// The pair transition, x += SwiGLU(LN(x) W1) W2 at C = 128 (fusedTransitionK's contract: x [rows][C] bf16 or f32
// in place, W1 [C][2I] f16 with the SiLU'd half first, W2 [I][C] f16), on CDNA's matrix cores in their own operand
// layouts. Elsewhere fusedTransitionK runs on the mma.sync fragment layouts (mfma.cuh), whose gathers cost most of its
// time.
//
// Both products are computed transposed, H^T = W1^T X^T and Y^T = W2^T G^T, with the pair rows as the MFMA's N
// dimension: lane (p, g) of a 16 x 16 tile (p = lane & 15, g = lane >> 4) owns pair row p throughout. With
// v_mfma_f32_16x16x32_f16 (or two v_mfma_f32_16x16x16_f16, see mma) the lane holds B[8g..8g+7][p] and
// D[4g..4g+3][p]; the order of the k dimension is free as long as A and B agree, and so is the order of the M
// dimension, since the weights are repacked once into exactly the A operands the lanes read. Both are chosen so that
// no value moves between lanes except in the LayerNorm's sums:
//
//   X^T, k-block kb   lane (p, g) holds channels 32 kb + 8g .. + 7 of its row, one 16-byte (bf16) load of x;
//                     the LayerNorm reduces over the four lanes p, p + 16, p + 32, p + 48.
//   H^T = W1^T X^T    32 intermediate columns a chunk: two 16-row blocks mb each for the SiLU'd half a and the linear
//                     half b, D row 4g + i of block mb being column 16 mb + 4g + i of the chunk.
//   G = silu(a) b     lane (p, g) has the 8 columns {16 mb + 4g + i} of its row: exactly a B operand of the second
//                     product, with its k slot 4 mb + i meaning that column.
//   Y^T = W2^T G^T    8 output blocks ob; D row 4g + i of block ob is output channel 32 (ob >> 1) + 8g + 4 (ob & 1) + i,
//                     so lane (p, g) ends with the same 32 channels of its row it loaded: the residual add and the store
//                     need no exchange.
//
// A workgroup is WAVES wavefronts of ROW_BLOCKS 16-row blocks each; its wavefronts share each chunk's weights (24
// fragments of 1 KiB, packed contiguously: see packedWeights) through LDS, double-buffered with one barrier a chunk, the
// next chunk's loads in flight during the current chunk's math. The numerics are fusedTransitionK's: the LayerNorm in
// f32 rounded to f16, f16 products with f32 accumulation, the gated value rounded to f16, the residual added in f32.
#pragma once
#if defined(__HIP__)
#include <climits>
#include <map>

namespace mfmat {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
#define LF_MFMAT 2      // v_mfma_f32_16x16x32_f16
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx90a__) || defined(__gfx942__))
#define LF_MFMAT 1      // v_mfma_f32_16x16x16_f16
#else
#define LF_MFMAT 0
#endif
// The device passes that hold the kernels: gfx950's. gfx942 and gfx90a (LF_MFMAT 1) are left out of the code objects
// until the kernel has run on their hardware (it passes the checks on them in an emulator); ready() is gfx950's alone.
// MFMAT_ALL_CDNA (a test build's -D, never a shipped one's) builds them for gfx942 and gfx90a too, for those checks.
#if !defined(__HIP_DEVICE_COMPILE__) || LF_MFMAT == 2 || (defined(MFMAT_ALL_CDNA) && LF_MFMAT)
#define LF_MFMAT_BUILT 1
#else
#define LF_MFMAT_BUILT 0
#endif

typedef _Float16 half4v __attribute__((ext_vector_type(4)));
typedef _Float16 half8v __attribute__((ext_vector_type(8)));
typedef float float4v __attribute__((ext_vector_type(4)));

constexpr int WAVE = 64;
constexpr int C = 128;              // the pair's channels
constexpr int KB = C / 32;          // k-blocks of the first product
constexpr int NC = 32;              // intermediate columns a chunk
constexpr int OB = C / 16;          // output blocks of the second product
constexpr int FRAGS = 2 * 2 * KB + OB;   // a chunk's A operands: W1's a and b halves (2 blocks x KB each), then W2's
constexpr int FRAG_HALVES = WAVE * 8;    // one A operand, 16 bytes a lane

template <int WAVES_, int ROW_BLOCKS_>
struct Config {
  static constexpr int WAVES = WAVES_, ROW_BLOCKS = ROW_BLOCKS_;
  static constexpr int THREADS = WAVES * WAVE, ROWS = WAVES * ROW_BLOCKS * 16;
  static constexpr int STAGE_HALVES = FRAGS * FRAG_HALVES, STAGE_LOADS = STAGE_HALVES / 8 / THREADS;
  static_assert(STAGE_HALVES % (8 * THREADS) == 0, "a chunk's weights split evenly into 16-byte loads");
};
// Measured on an MI355X at 4,967 tokens against the alternatives: 8 x 1 and 4 x 1 row blocks (more wavefronts, each
// LDS read feeding fewer MFMAs) take 1.2 times the time. 4 x 2 is 240 VGPRs, two wavefronts a SIMD.
using TransitionConfig = Config<4, 2>;

// c + A (16 x 32) B (32 x 16) with each lane's eight k slots as above. Where the 32-deep instruction is missing, two
// 16-deep ones take slots 0-3 and 4-7: a lane's A slot still meets the same B slot, so the sum is the same up to the
// order of the f32 additions.
__device__ __forceinline__ float4v mma(half8v a, half8v b, float4v c) {
#if LF_MFMAT == 2
  return __builtin_amdgcn_mfma_f32_16x16x32_f16(a, b, c, 0, 0, 0);
#elif LF_MFMAT == 1
  const half4v alo = __builtin_shufflevector(a, a, 0, 1, 2, 3), ahi = __builtin_shufflevector(a, a, 4, 5, 6, 7);
  const half4v blo = __builtin_shufflevector(b, b, 0, 1, 2, 3), bhi = __builtin_shufflevector(b, b, 4, 5, 6, 7);
  c = __builtin_amdgcn_mfma_f32_16x16x16f16(alo, blo, c, 0, 0, 0);
  return __builtin_amdgcn_mfma_f32_16x16x16f16(ahi, bhi, c, 0, 0, 0);
#else
  return c;   // (not instantiated for any other target: see LF_MFMAT_BUILT)
#endif
}

// Where slot s of lane `lane` of chunk j's fragment f comes from, as an index into W1 followed by W2. Fragments
// 0 .. 4 KB - 1 are W1's, (half, mb, kb) in that nesting (half 0 the SiLU'd a, 1 the linear b); then W2's OB output
// blocks.
__host__ __device__ inline size_t fragSource(int I, int j, int f, int lane, int s) {
  const int p = lane & 15, g = lane >> 4;
  if (f < 4 * KB) {
    const int half = f / (2 * KB), mb = f / KB % 2, kb = f % KB;
    const int channel = 32 * kb + 8 * g + s, column = half * I + j * NC + 16 * mb + p;
    return (size_t)channel * 2 * I + column;
  }
  const int ob = f - 4 * KB;
  const int k = j * NC + 16 * (s >> 2) + 4 * g + (s & 3), out = 32 * (ob >> 1) + 8 * (p >> 2) + 4 * (ob & 1) + (p & 3);
  return (size_t)C * 2 * I + (size_t)k * C + out;   // (W2 follows W1 in packWeightsK's source numbering)
}
#if LF_MFMAT_BUILT
__global__ void packWeightsK(const _Float16* __restrict__ w1, const _Float16* __restrict__ w2, int I,
                             _Float16* __restrict__ packed) {
  const size_t count = (size_t)I / NC * FRAGS * FRAG_HALVES, w1Count = (size_t)C * 2 * I;
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < count; e += (size_t)gridDim.x * blockDim.x) {
    const int s = (int)(e % 8), lane = (int)(e / 8 % WAVE), f = (int)(e / FRAG_HALVES % FRAGS), j = (int)(e / FRAG_HALVES / FRAGS);
    const size_t src = fragSource(I, j, f, lane, s);
    packed[e] = src < w1Count ? w1[src] : w2[src - w1Count];
  }
}
#endif

// Eight consecutive channels of a row as stored (bf16 or f32), 16- or 32-byte aligned; the representation copies are
// constant-size memcpys, which compile to single vector loads and stores
template <class PT>
struct Slice8;
template <>
struct Slice8<__hip_bfloat16> {
  uint32_t words[4] = {};   // two bf16 each, the lower channel in the low half
  __device__ void load(const void* p) { __builtin_memcpy(words, __builtin_assume_aligned(p, 16), sizeof(words)); }
  __device__ float at(int i) const {
    const uint32_t w = words[i >> 1];
    return __uint_as_float(i & 1 ? w & 0xffff0000u : w << 16);
  }
  __device__ static void store(void* p, const float (&v)[8]) {
    uint32_t out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __hip_bfloat162 h = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
      static_assert(sizeof(h) == sizeof(out[i]), "a bf16 pair is one word");
      __builtin_memcpy(&out[i], &h, sizeof(out[i]));
    }
    __builtin_memcpy(__builtin_assume_aligned(p, 16), out, sizeof(out));
  }
};
template <>
struct Slice8<float> {
  float values[8] = {};
  __device__ void load(const void* p) { __builtin_memcpy(values, __builtin_assume_aligned(p, 16), sizeof(values)); }
  __device__ float at(int i) const { return values[i]; }
  __device__ static void store(void* p, const float (&v)[8]) { __builtin_memcpy(__builtin_assume_aligned(p, 16), v, sizeof(v)); }
};

// A lane's 32 values summed as a binary tree, as the lanes' sums are combined below: a row of equal values then has an
// exact mean, so its deviations are exactly 0 and the LayerNorm gives the offset, where a sequential sum's rounding
// error would be divided by sqrt(eps).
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
__device__ __forceinline__ float sumOverRow(float v) {   // over the four lanes that hold one row
  v += __shfl_xor(v, 16);
  return v + __shfl_xor(v, 32);
}

// One 16-row block of a wavefront: its rows LayerNorm'd as B operands, and Y^T
struct RowBlock {
  half8v xn[KB];
  float4v y[OB] = {};
};

// Load the block's rows (zeros past the end) and LayerNorm them: f32 statistics with the exact two-pass variance,
// rounded to f16, as fusedTransitionK's lnRowsToShared
template <class PT>
__device__ void loadAndNormalize(RowBlock& b, const PT* x, size_t row, size_t rows, const float* lnScale,
                                 const float* lnOffset) {
  const int g = (threadIdx.x >> 4) & 3;
  Slice8<PT> in[KB];
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) {
    if (row < rows) in[kb].load(x + row * C + 32 * kb + 8 * g);
  }
  float v[KB * 8];
#pragma unroll
  for (int i = 0; i < KB * 8; ++i) v[i] = in[i / 8].at(i % 8);
  const float mean = sumOverRow(pairwiseSum(v)) / C;
#pragma unroll
  for (int i = 0; i < KB * 8; ++i) v[i] = (v[i] - mean) * (v[i] - mean);
  const float inv = rsqrtf(sumOverRow(pairwiseSum(v)) / C + 1e-5f);
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) {
    const int c = 32 * kb + 8 * g;
    const float4 s0 = *reinterpret_cast<const float4*>(lnScale + c), s1 = *reinterpret_cast<const float4*>(lnScale + c + 4);
    const float4 o0 = *reinterpret_cast<const float4*>(lnOffset + c), o1 = *reinterpret_cast<const float4*>(lnOffset + c + 4);
    const float sc[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w}, of[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) b.xn[kb][i] = (_Float16)((in[kb].at(i) - mean) * inv * sc[i] + of[i]);
  }
}

__device__ __forceinline__ float silu(float v) { return v * __builtin_amdgcn_rcpf(1.f + __expf(-v)); }

// One chunk of 32 intermediate columns for a wavefront's row blocks: H^T, the SwiGLU, and Y^T += W2^T G^T, each A
// operand read from LDS once for all the blocks
template <int RB>
__device__ __forceinline__ void chunk(const _Float16* stage, RowBlock (&blocks)[RB]) {
  const int lane = threadIdx.x & (WAVE - 1);
  auto frag = [&](int f) { return *reinterpret_cast<const half8v*>(stage + f * FRAG_HALVES + lane * 8); };
  float4v h[RB][2][2] = {};   // [block][a or b][mb]
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int mb = 0; mb < 2; ++mb) {
        const half8v a = frag((half * 2 + mb) * KB + kb);
#pragma unroll
        for (int r = 0; r < RB; ++r) h[r][half][mb] = mma(a, blocks[r].xn[kb], h[r][half][mb]);
      }
    }
  }
  half8v gated[RB];
#pragma unroll
  for (int r = 0; r < RB; ++r) {
#pragma unroll
    for (int mb = 0; mb < 2; ++mb) {
#pragma unroll
      for (int i = 0; i < 4; ++i) gated[r][4 * mb + i] = (_Float16)(silu(h[r][0][mb][i]) * h[r][1][mb][i]);
    }
  }
#pragma unroll
  for (int ob = 0; ob < OB; ++ob) {
    const half8v a = frag(4 * KB + ob);
#pragma unroll
    for (int r = 0; r < RB; ++r) blocks[r].y[ob] = mma(a, gated[r], blocks[r].y[ob]);
  }
}

// The block's residual add and store: lane (p, g)'s channels 32 kb + 8g + 4h + i are Y^T block 2 kb + h, element i.
// The rows are read again (mostly from L2): kept in registers from the LayerNorm's load they cost a wavefront a SIMD,
// and the kernel 1.9 times the time on an MI355X.
template <class PT>
__device__ void addAndStore(const RowBlock& b, PT* x, size_t row, size_t rows) {
  if (row >= rows) return;
  const int g = (threadIdx.x >> 4) & 3;
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) {
    PT* at = x + row * C + 32 * kb + 8 * g;
    Slice8<PT> in;
    in.load(at);
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = in.at(i) + b.y[2 * kb + i / 4][i % 4];
    Slice8<PT>::store(at, v);
  }
}

// One thread's share of a chunk's packed weights on their way from global memory to LDS
template <class Cfg>
struct StageLoad {
  uint4 v[Cfg::STAGE_LOADS];
  __device__ void load(const _Float16* src) {
#pragma unroll
    for (int i = 0; i < Cfg::STAGE_LOADS; ++i) v[i] = reinterpret_cast<const uint4*>(src)[threadIdx.x + i * Cfg::THREADS];
  }
  __device__ void store(_Float16* dst) const {
#pragma unroll
    for (int i = 0; i < Cfg::STAGE_LOADS; ++i) reinterpret_cast<uint4*>(dst)[threadIdx.x + i * Cfg::THREADS] = v[i];
  }
};

template <class Cfg, class PT>
__global__ void __launch_bounds__(Cfg::THREADS) transitionK(PT* __restrict__ x, size_t rows,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const _Float16* __restrict__ packed, int I) {
  __shared__ alignas(16) _Float16 stages[2][Cfg::STAGE_HALVES];   // (read and written 16 bytes at a time)
  const int wave = threadIdx.x / WAVE, p = threadIdx.x & 15;
  const size_t row0 = (size_t)blockIdx.x * Cfg::ROWS + (size_t)wave * Cfg::ROW_BLOCKS * 16 + p;
  const int chunks = I / NC;

  StageLoad<Cfg> next;
  next.load(packed);
  RowBlock blocks[Cfg::ROW_BLOCKS];
#pragma unroll
  for (int r = 0; r < Cfg::ROW_BLOCKS; ++r) loadAndNormalize(blocks[r], x, row0 + 16 * r, rows, lnScale, lnOffset);
  next.store(stages[0]);
  __syncthreads();
  for (int j = 0; j < chunks; ++j) {
    // (the last chunk loads itself again, unused: a branch around the loads put them in scratch)
    next.load(packed + (size_t)min(j + 1, chunks - 1) * Cfg::STAGE_HALVES);
    chunk(stages[j & 1], blocks);
    // the other buffer was last read in chunk j - 1, before the barrier that ended it
    next.store(stages[(j + 1) & 1]);
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < Cfg::ROW_BLOCKS; ++r) addAndStore(blocks[r], x, row0 + 16 * r, rows);
}

// W1 and W2 packed for transitionK, made once a weight pair and kept (I / NC x 24 KiB, 384 KiB at I 512)
inline const _Float16* packedWeights(const half* w1, const half* w2, int I) {
  static LF_TLS std::map<std::pair<const half*, const half*>, _Float16*> packs;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& kv : packs) CK(cudaFreeAsync(kv.second, STREAM)); packs.clear(); });
    hooked = true;
  }
  auto it = packs.find({w1, w2});
  if (it != packs.end()) return it->second;
  const size_t count = (size_t)I / NC * FRAGS * FRAG_HALVES;
  _Float16* out = reinterpret_cast<_Float16*>(poolAllocT<half>(count));
#if LF_MFMAT_BUILT
  packWeightsK<<<(unsigned)std::min<size_t>((count + 255) / 256, 4096), 256, 0, STREAM>>>(
    reinterpret_cast<const _Float16*>(w1), reinterpret_cast<const _Float16*>(w2), I, out);
#endif
  return packs[{w1, w2}] = out;
}

// whether this process's pair transition takes transitionRun: an MI350-series GPU (gfx950), unless --no-mfma-transition
// keeps fusedTransitionK. (See LF_MFMAT_BUILT.)
inline bool ready() {
  static const bool on = [] {
    if (proc().noMfmaTransition) return false;
    int d; hipDeviceProp_t p; CK(cudaGetDevice(&d)); CK(hipGetDeviceProperties(&p, d));
    return !strncmp(p.gcnArchName, "gfx950", 6);
  }();
  return on;
}
// fusedTransitionRaw's AF3 form (C 128, SwiGLU, no biases) on the matrix cores; false where it does not apply
inline bool transitionRun(float* x, size_t rows, int Cin, int I, const float* lnScale, const float* lnOffset,
                          const half* W1, const half* W2, bool pairBf16) {
  using Cfg = TransitionConfig;
  if (Cin != C || I <= 0 || I % NC) return false;
  if (rows == 0) return true;
  const size_t blocks = (rows + Cfg::ROWS - 1) / Cfg::ROWS;
  // (a launch's work-items stay below 2^32: 2^31 rows, 512 GiB of bf16 pair, more than any one GPU holds)
  if (blocks * Cfg::THREADS > UINT_MAX) { fprintf(stderr, "mfmat::transitionRun: %zu rows is too many for one launch\n", rows); lfExit(1); }
  const _Float16* packed = packedWeights(W1, W2, I);
#if LF_MFMAT_BUILT
  if (pairBf16)
    transitionK<Cfg, __hip_bfloat16><<<(unsigned)blocks, Cfg::THREADS, 0, STREAM>>>(
      reinterpret_cast<__hip_bfloat16*>(x), rows, lnScale, lnOffset, packed, I);
  else
    transitionK<Cfg, float><<<(unsigned)blocks, Cfg::THREADS, 0, STREAM>>>(x, rows, lnScale, lnOffset, packed, I);
#endif
  return true;
}
}  // namespace mfmat
#else
namespace mfmat {     // (NVIDIA GPUs: never taken)
inline bool ready() { return false; }
template <class... A> inline bool transitionRun(A&&...) { return false; }
}  // namespace mfmat
#endif
