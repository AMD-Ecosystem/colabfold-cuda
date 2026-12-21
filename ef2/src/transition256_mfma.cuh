// The widening half of a 256-channel pair transition, gated = SwiGLU(LN(x) W1) (transitionUpK's contract: x [rows][C]
// f32 or bf16, W1 [C][2I] f16 with the SiLU'd half first, gated [rows][I] f16), on CDNA's matrix cores in their own
// operand layouts, as transition_mfma.cuh's C = 128 transition (whose layout comment applies, and whose LayerNorm,
// operand and MFMA helpers this uses).
//
// H^T = W1^T X^T with the pair rows as the MFMA's N dimension: lane (p, g) holds channels 32 kb + 8g .. + 7 of row p
// as the B operand of k-block kb (8 of them at C = 256). The M order is free, and the 32 columns of a chunk are
// assigned so that lane (p, g) ends with 8 consecutive gated columns of its row: D row 4g + i of block mb (mb = 0, 1) is
// column 8g + 4mb + i, so each lane stores 16 contiguous bytes a chunk and the four lanes of a row 64.
//
// A workgroup is WAVES wavefronts of ROW_BLOCKS 16-row blocks each; the packed W1 (32 fragments of 1 KiB a chunk of 32
// columns) streams through LDS double-buffered, one barrier a chunk, the next chunk's loads in flight during the
// current chunk's math. The numerics are transitionUpK's: the LayerNorm in f32 rounded to f16, f16 products with f32
// accumulation, the gated value rounded to f16.
#pragma once
#include "../../af3/src/transition_mfma.cuh"
#if defined(__HIP__)

namespace mfmatu {
using mfmat::FRAG_HALVES;
using mfmat::WAVE;
using mfmat::float4v;
using mfmat::half8v;

constexpr int C = 256;
constexpr int KB = C / 32;           // k-blocks
constexpr int NC = 32;               // gated columns a chunk
constexpr int MB = NC / 16;          // 16-row M blocks a chunk and half
constexpr int FRAGS = 2 * MB * KB;   // a chunk's A operands: (half, mb, kb), half 0 the SiLU'd a, 1 the linear b

template <int WAVES_, int ROW_BLOCKS_>
struct Config {
  static constexpr int WAVES = WAVES_, ROW_BLOCKS = ROW_BLOCKS_;
  static constexpr int THREADS = WAVES * WAVE, ROWS = WAVES * ROW_BLOCKS * 16;
  static constexpr int STAGE_HALVES = FRAGS * FRAG_HALVES, STAGE_LOADS = STAGE_HALVES / 8 / THREADS;
  static_assert(STAGE_HALVES % (8 * THREADS) == 0, "a chunk's weights split evenly into 16-byte loads");
};
// Measured on an MI355X at 1,208 tokens: 8 x 1 row blocks 2.69 ms, 4 x 2 2.75 (313 VGPRs, one wavefront a SIMD),
// 4 x 1 2.81. 8 x 1 is 256 VGPRs, two wavefronts a SIMD, one workgroup a CU (64 KiB of LDS).
using TransUpConfig = Config<8, 1>;

// Where slot s of lane `lane` of chunk j's fragment f comes from: an index into W1 [C][2I]
__host__ __device__ inline size_t fragSource(int I, int j, int f, int lane, int s) {
  const int p = lane & 15, g = lane >> 4;
  const int half = f / (MB * KB), mb = f / KB % MB, kb = f % KB;
  const int channel = 32 * kb + 8 * g + s, column = half * I + j * NC + 8 * (p >> 2) + 4 * mb + (p & 3);
  return (size_t)channel * 2 * I + column;
}
// Load row `row` (zeros past the end) and LayerNorm it into the lane's B operands, xn[kb] = channels 32 kb + 8g .. + 7:
// f32 statistics with the exact two-pass variance, rounded to f16. The sums are the binary tree over the lane's 64
// values that transition_mfma.cuh's pairwiseSum takes, built a slice of 8 at a time (so a row of equal values still
// has an exact mean).
template <class PT>
__device__ void normalizeRow(half8v (&xn)[KB], const PT* x, size_t row, size_t rows, const float* lnScale,
                             const float* lnOffset) {
  const int g = (threadIdx.x >> 4) & 3;
  mfmat::Slice8<PT> in[KB];
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) {
    if (row < rows) in[kb].load(x + row * C + 32 * kb + 8 * g);
  }
  float part[KB];
  auto slice = [&](int kb, auto&& f) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = f(in[kb].at(i));
    return mfmat::pairwiseSum(v);
  };
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) part[kb] = slice(kb, [](float v) { return v; });
  const float mean = mfmat::sumOverRow(mfmat::pairwiseSum(part)) / C;
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) part[kb] = slice(kb, [&](float v) { return (v - mean) * (v - mean); });
  const float inv = rsqrtf(mfmat::sumOverRow(mfmat::pairwiseSum(part)) / C + 1e-5f);
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) {
    const int c = 32 * kb + 8 * g;
    float sc[8], of[8];
    __builtin_memcpy(sc, __builtin_assume_aligned(lnScale + c, 16), sizeof(sc));
    __builtin_memcpy(of, __builtin_assume_aligned(lnOffset + c, 16), sizeof(of));
#pragma unroll
    for (int i = 0; i < 8; ++i) xn[kb][i] = (_Float16)((in[kb].at(i) - mean) * inv * sc[i] + of[i]);
  }
}

#if LF_MFMAT_BUILT
__global__ void packWeightsK(const _Float16* __restrict__ w1, int I, _Float16* __restrict__ packed) {
  const size_t count = (size_t)I / NC * FRAGS * FRAG_HALVES;
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < count; e += (size_t)gridDim.x * blockDim.x) {
    const int s = (int)(e % 8), lane = (int)(e / 8 % WAVE), f = (int)(e / FRAG_HALVES % FRAGS), j = (int)(e / FRAG_HALVES / FRAGS);
    packed[e] = w1[fragSource(I, j, f, lane, s)];
  }
}
#endif

// One chunk of NC gated columns for a wavefront's row blocks: H^T for both halves, then the SwiGLU, each A operand
// read from LDS once for all the blocks; out[r][4 mb + i] is lane (p, g)'s column 8g + 4 mb + i of row block r
template <int RB>
__device__ __forceinline__ void chunk(const _Float16* stage, const half8v (&xn)[RB][KB], half8v (&out)[RB]) {
  const int lane = threadIdx.x & (WAVE - 1);
  auto frag = [&](int f) { return *reinterpret_cast<const half8v*>(stage + f * FRAG_HALVES + lane * 8); };
  float4v h[RB][2][MB] = {};   // [block][a or b][mb]
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const half8v a = frag((half * MB + mb) * KB + kb);
#pragma unroll
        for (int r = 0; r < RB; ++r) h[r][half][mb] = mfmat::mma(a, xn[r][kb], h[r][half][mb]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RB; ++r) {
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
#pragma unroll
      for (int i = 0; i < 4; ++i) out[r][4 * mb + i] = (_Float16)(mfmat::silu(h[r][0][mb][i]) * h[r][1][mb][i]);
    }
  }
}

template <class Cfg>
struct StageLoad {
  uint4 v[Cfg::STAGE_LOADS];
  __device__ void load(const _Float16* src) {
#pragma unroll
    for (int i = 0; i < Cfg::STAGE_LOADS; ++i) __builtin_memcpy(&v[i], __builtin_assume_aligned(src + (threadIdx.x + i * Cfg::THREADS) * 8, 16), 16);
  }
  __device__ void store(_Float16* dst) const {
#pragma unroll
    for (int i = 0; i < Cfg::STAGE_LOADS; ++i) __builtin_memcpy(__builtin_assume_aligned(dst + (threadIdx.x + i * Cfg::THREADS) * 8, 16), &v[i], 16);
  }
};

template <class Cfg, class PT>
__global__ void __launch_bounds__(Cfg::THREADS) transitionUpK(const PT* __restrict__ x, size_t rows,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const _Float16* __restrict__ packed, int I,
    _Float16* __restrict__ gated) {
  __shared__ alignas(16) _Float16 stages[2][Cfg::STAGE_HALVES];   // (read and written 16 bytes at a time)
  constexpr int RB = Cfg::ROW_BLOCKS;
  const int wave = threadIdx.x / WAVE, p = threadIdx.x & 15, g = (threadIdx.x >> 4) & 3;
  const size_t row0 = (size_t)blockIdx.x * Cfg::ROWS + (size_t)wave * RB * 16 + p;
  const int chunks = I / NC;

  StageLoad<Cfg> next;
  next.load(packed);
  half8v xn[RB][KB];
#pragma unroll
  for (int r = 0; r < RB; ++r) normalizeRow(xn[r], x, row0 + 16 * r, rows, lnScale, lnOffset);
  next.store(stages[0]);
  __syncthreads();
  for (int j = 0; j < chunks; ++j) {
    // (the last chunk loads itself again, unused: a branch around the loads put them in scratch)
    next.load(packed + (size_t)min(j + 1, chunks - 1) * Cfg::STAGE_HALVES);
    half8v out[RB];
    chunk(stages[j & 1], xn, out);
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const size_t row = row0 + 16 * r;
      if (row < rows) __builtin_memcpy(__builtin_assume_aligned(gated + row * I + j * NC + 8 * g, 16), &out[r], 16);
    }
    // the other buffer was last read in chunk j - 1, before the barrier that ended it
    next.store(stages[(j + 1) & 1]);
    __syncthreads();
  }
}

// W1 packed for transitionUpK, made once a weight and kept (I / NC x 32 KiB, 1 MiB at I 1024)
inline const _Float16* packedWeights(const half* w1, int I) {
  static LF_TLS std::map<const half*, _Float16*> packs;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& kv : packs) CK(cudaFreeAsync(kv.second, STREAM)); packs.clear(); });
    hooked = true;
  }
  auto it = packs.find(w1);
  if (it != packs.end()) return it->second;
  const size_t count = (size_t)I / NC * FRAGS * FRAG_HALVES;
  _Float16* out = reinterpret_cast<_Float16*>(poolAllocT<half>(count));
#if LF_MFMAT_BUILT
  packWeightsK<<<(unsigned)std::min<size_t>((count + 255) / 256, 4096), 256, 0, STREAM>>>(
    reinterpret_cast<const _Float16*>(w1), I, out);
#endif
  return packs[w1] = out;
}

// transitionUpK<256>'s widening (C 256, SwiGLU) on the matrix cores, where mfmat::ready(); false where it does not apply
inline bool transitionUpRun(const float* x, bool pairBf16, size_t rows, int Cin, int I, const float* lnScale,
                            const float* lnOffset, const half* W1, half* gated) {
  using Cfg = TransUpConfig;
  if (Cin != C || I <= 0 || I % NC) return false;
  auto aligned = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
  if (!aligned(x) || !aligned(lnScale) || !aligned(lnOffset) || !aligned(W1) || !aligned(gated)) return false;
  if (rows == 0) return true;
  const size_t blocks = (rows + Cfg::ROWS - 1) / Cfg::ROWS;
  // (a launch's work-items stay below 2^32)
  if (blocks * Cfg::THREADS > UINT_MAX) { fprintf(stderr, "mfmatu::transitionUpRun: %zu rows is too many for one launch\n", rows); lfExit(1); }
  const _Float16* packed = packedWeights(W1, I);
  _Float16* out = reinterpret_cast<_Float16*>(gated);
#if LF_MFMAT_BUILT
  if (pairBf16)
    transitionUpK<Cfg, __hip_bfloat16><<<(unsigned)blocks, Cfg::THREADS, 0, STREAM>>>(
      reinterpret_cast<const __hip_bfloat16*>(x), rows, lnScale, lnOffset, packed, I, out);
  else
    transitionUpK<Cfg, float><<<(unsigned)blocks, Cfg::THREADS, 0, STREAM>>>(x, rows, lnScale, lnOffset, packed, I, out);
#endif
  return true;
}
}  // namespace mfmatu
#else
namespace mfmatu {     // (NVIDIA GPUs: never taken)
template <class... A> inline bool transitionUpRun(A&&...) { return false; }
}  // namespace mfmatu
#endif
