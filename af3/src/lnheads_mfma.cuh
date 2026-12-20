// The pair-logit projection out[h][r] = (LN(x[r]) W)[h] + rowBias[r] at C = 128 and 16 heads (lnHeadsK's contract
// without its bias form: x [rows][C] bf16 or f32, W [C][16] f16, out [16][rows] f32), on CDNA's matrix cores in their
// own operand layouts. Elsewhere lnHeadsK runs on the mma.sync fragment layouts (mfma.cuh), whose gathers cost most of
// its time; the kernel reads 256 or 512 bytes a row and writes 64, so it is bound by memory once those are gone.
//
// The product is computed transposed, out^T = W^T X^T, in transition_mfma.cuh's layouts: lane (p, g) of a 16-row block
// (p = lane & 15, g = lane >> 4) loads channels 32 kb + 8g .. + 7 of row p for each k-block kb, LayerNorms them with
// the three other lanes of the row (mfmat::loadAndNormalize, whose numerics are lnRowsToShared's), and holds them as
// the B operand; A is W^T, packed once into the lanes' order. Lane (p, g) ends with heads 4g .. 4g + 3 of row p, so
// each of its four stores puts 16 consecutive rows of one head in 64 contiguous bytes. Each 32-deep product starts
// from zero and is added in f32 (an f16 MFMA does not return an exactly rounded sum; the output is f32).
#pragma once
#if defined(__HIP__)
#include "transition_mfma.cuh"

namespace mfmat {
constexpr int LH_HEADS = 16;
constexpr int LH_PACKED_HALVES = KB * FRAG_HALVES;

template <int WAVES_, int ROW_BLOCKS_>
struct LnHeadsConfig {
  static constexpr int WAVES = WAVES_, ROW_BLOCKS = ROW_BLOCKS_, THREADS = WAVES * WAVE, ROWS = WAVES * ROW_BLOCKS * 16;
};
// Measured on an MI355X (bf16 pair, 1.46 M and 24.7 M rows), against 2 x 2's 0.106 and 1.84 ms: 4 x 2 1.05 and 1.00,
// 1 x 4 1.04 and 1.00, 4 x 1 1.20 and 1.17, 8 x 1 1.41 and 1.38, 2 x 8 1.57 and 1.46 times that.
using LnHeadsCfg = LnHeadsConfig<2, 2>;

#if LF_MFMAT_BUILT
// [kb][lane][8]: lane (p, g) of k-block kb holds W[32 kb + 8g + s][p], s = 0 .. 7. (A template, so that only the code
// objects that launch it hold it.)
template <int HEADS = LH_HEADS>
__global__ void packHeadsK(const _Float16* __restrict__ w, _Float16* __restrict__ packed) {
  for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < LH_PACKED_HALVES; e += gridDim.x * blockDim.x) {
    const int s = e % 8, lane = e / 8 % WAVE, kb = e / FRAG_HALVES;
    packed[e] = w[(32 * kb + 8 * (lane >> 4) + s) * HEADS + (lane & 15)];
  }
}

template <class Cfg, class PT>
__global__ void __launch_bounds__(Cfg::THREADS) lnHeadsK(const PT* __restrict__ x, size_t rows,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const _Float16* __restrict__ packed,
    const float* __restrict__ rowBias, float* __restrict__ out) {
  const int lane = threadIdx.x & (WAVE - 1), wave = threadIdx.x / WAVE, g = lane >> 4;
  const size_t row0 = (size_t)blockIdx.x * Cfg::ROWS + (size_t)wave * Cfg::ROW_BLOCKS * 16 + (lane & 15);
  half8v w[KB];
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) w[kb] = *reinterpret_cast<const half8v*>(packed + kb * FRAG_HALVES + lane * 8);
  RowBlock blocks[Cfg::ROW_BLOCKS];
#pragma unroll
  for (int r = 0; r < Cfg::ROW_BLOCKS; ++r) loadAndNormalize(blocks[r], x, row0 + 16 * r, rows, lnScale, lnOffset);
#pragma unroll
  for (int r = 0; r < Cfg::ROW_BLOCKS; ++r) {
    const float4v zero = {};
    float4v acc = zero;
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) acc += mma(w[kb], blocks[r].xn[kb], zero);
    const size_t row = row0 + 16 * r;
    if (row < rows) {
      const float rb = rowBias ? rowBias[row] : 0.f;
      float v[4];
      static_assert(sizeof(v) == sizeof(acc), "four f32 heads");
      __builtin_memcpy(v, &acc, sizeof(v));
#pragma unroll
      for (int i = 0; i < 4; ++i) out[(size_t)(4 * g + i) * rows + row] = v[i] + rb;
    }
  }
}
#endif

template <int HEADS = LH_HEADS>   // (a template, as packHeadsK is)
inline const _Float16* packedHeads(const half* w) {
  static LF_TLS std::map<const half*, _Float16*> packs;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& kv : packs) CK(cudaFreeAsync(kv.second, STREAM)); packs.clear(); });
    hooked = true;
  }
  auto it = packs.find(w);
  if (it != packs.end()) return it->second;
  _Float16* out = reinterpret_cast<_Float16*>(poolAllocT<half>(LH_PACKED_HALVES));
#if LF_MFMAT_BUILT
  packHeadsK<HEADS><<<LH_PACKED_HALVES / 256, 256, 0, STREAM>>>(reinterpret_cast<const _Float16*>(w), out);
#endif
  return packs[w] = out;
}

// whether this process's pair-logit projection takes lnHeadsRun: an MI350-series GPU (gfx950), unless --no-mfma-ln-heads
// keeps lnHeadsK. (See LF_MFMAT_BUILT.)
inline bool lnHeadsReady() {
  static const bool on = [] {
    if (proc().noMfmaLnHeads) return false;
    int d; hipDeviceProp_t p; CK(cudaGetDevice(&d)); CK(hipGetDeviceProperties(&p, d));
    return !strncmp(p.gcnArchName, "gfx950", 6);
  }();
  return on;
}
// lnHeadsRaw's form without biasOut (C 128, 16 heads) on the matrix cores; false where it does not apply
template <int N, int CIN>
inline bool lnHeadsRun(const float* x, const float* lnScale, const float* lnOffset, const half* w, float* out, size_t rows,
                       const float* rowBias, bool pairBf16) {
  using Cfg = LnHeadsCfg;
  auto aligned16 = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
  if (N != LH_HEADS || CIN != C || !aligned16(x) || !aligned16(lnScale) || !aligned16(lnOffset)) return false;
  if (rows == 0) return true;
  const size_t blocks = (rows + Cfg::ROWS - 1) / Cfg::ROWS;
  // (a launch's work-items stay below 2^32: 2^31 rows, 512 GiB of bf16 pair, more than any one GPU holds)
  if (blocks * Cfg::THREADS > UINT_MAX) { fprintf(stderr, "mfmat::lnHeadsRun: %zu rows is too many for one launch\n", rows); lfExit(1); }
  const _Float16* packed = packedHeads<>(w);
#if LF_MFMAT_BUILT
  if (pairBf16)
    lnHeadsK<Cfg, __hip_bfloat16><<<(unsigned)blocks, Cfg::THREADS, 0, STREAM>>>(
      reinterpret_cast<const __hip_bfloat16*>(x), rows, lnScale, lnOffset, packed, rowBias, out);
  else
    lnHeadsK<Cfg, float><<<(unsigned)blocks, Cfg::THREADS, 0, STREAM>>>(x, rows, lnScale, lnOffset, packed, rowBias, out);
#endif
  return true;
}
}  // namespace mfmat
#else
namespace mfmat {     // (NVIDIA GPUs: never taken)
inline bool lnHeadsReady() { return false; }
template <int N, int CIN, class... A> inline bool lnHeadsRun(A&&...) { return false; }
}  // namespace mfmat
#endif
