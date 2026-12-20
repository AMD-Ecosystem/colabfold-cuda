// The pair transition's widening on the FP8 tensor cores (mma.sync m16n8k32 e4m3, sm_89+): gated[r] = SwiGLU(LN(x[r]) W1),
// written e4m3 for the FP8 second GEMM. transitionUpK's mid form, the operands e4m3: the LN'd rows (unscaled - LayerNorm
// keeps them well inside e4m3's range, as the triangle's FP8 operands are) as A fragments, 32 registers a thread where
// f16's were 64; W1 at a per-tensor scale (448 / max|W1|, undone in the epilogue), its chunks [NC columns][C] with k
// contiguous so a B fragment is one 32-bit shared load, the rows padded 16 bytes (conflict-free across a fragment's eight
// columns). A block is 8 warps of 16 rows, the rows normed 32 at a time (four rounds) into 17 KB; the weight chunks
// double-buffered beside them, 34 KB a block: two an SM on a GB10.
#pragma once
#include <cuda_fp8.h>

namespace tf8 {
constexpr int C = 256, WARPS = 8, R = 16 * WARPS, XR = 32, ROUNDS = R / XR, LDX = C + 8, NC = 32, LDW = C + 16;
constexpr size_t XS = (size_t)XR * LDX * 2, STAGE = (size_t)2 * NC * LDW;
constexpr int LDO = NC + 16;                        // a warp's output tile [16][NC] e4m3, staged for 16-byte stores
constexpr size_t smem() { return 2 * STAGE + (size_t)WARPS * 16 * LDO; }      // (the rows reuse stage 1, issued only once they are fragments)
static_assert(XS <= STAGE, "the normed rows fit in a stage");

// (an sm_89 instruction, and PTX ISA 8.4's - CUDA 12.4 on: a build for an older card, or by an older toolkit, compiles a
// trap in its place, since ptxas refuses the mma there; trunk.cuh launches this kernel only where the card has FP8
// tensor instructions, fp8Tensor(), and this toolkit built them, BUILT)
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 4))
constexpr bool BUILT = true;
#else
constexpr bool BUILT = false;
#endif
__device__ __forceinline__ void mma8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(LF_CUDA_ARCH) && LF_CUDA_ARCH >= 890 && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 4))
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1;
  __trap();
#endif
}
// four consecutive halves -> four e4m3 in one register (element 0 in the low byte)
__device__ __forceinline__ uint32_t f8x4(const half* p) {
  uint2 v = *reinterpret_cast<const uint2*>(p);
  __nv_fp8x2_e4m3 lo(__half22float2(*reinterpret_cast<half2*>(&v.x))), hi(__half22float2(*reinterpret_cast<half2*>(&v.y)));
  return (uint32_t)lo.__x | ((uint32_t)hi.__x << 16);
}

// W1f8: [I / NC chunks][a, b][NC][C] e4m3 (scaled); invS = 1 / that scale. PT: the pair's type (bf16 under PAIR16)
template <class PT>
__global__ void __launch_bounds__(WARPS * 32, 2)
transitionUpF8K(const float* __restrict__ x, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                const __nv_fp8_e4m3* __restrict__ W1f8, float invS, __nv_fp8_e4m3* __restrict__ gated, size_t rows, int I) {
  extern __shared__ __align__(16) unsigned char shm[];
  unsigned char* stages = shm;
  half* Xs = (half*)(shm + STAGE);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;
  const int chunks = I / NC;
  auto issue = [&](int j, int st) {
    // a chunk is 2 * NC rows of C bytes: C / 16 pieces a row, 2 * NC * C / 16 = 512 pieces, two a thread
    const unsigned char* src = reinterpret_cast<const unsigned char*>(W1f8) + (size_t)j * 2 * NC * C;
    unsigned char* dst = stages + st * STAGE;
#pragma unroll
    for (int it = 0; it < (2 * NC * C / 16) / (WARPS * 32); ++it) {
      int piece = it * WARPS * 32 + threadIdx.x, row = piece / (C / 16), col = (piece % (C / 16)) * 16;
      cpAsync16(dst + row * LDW + col, src + (size_t)row * C + col, true);
    }
    cpCommit();
  };
  issue(0, 0);
  uint32_t xa[C / 32][4];
#pragma unroll 1
  for (int rd = 0; rd < ROUNDS; ++rd) {
    lnRowsToShared<C, XR, WARPS, PT>(x, [&](int r) { size_t row = row0 + rd * XR + r; return row < rows ? row : SIZE_MAX; },
                                    lnScale, lnOffset, Xs, LDX, warp, lane);
    __syncthreads();
    if (warp * 16 / XR == rd) {
      const half* ra = Xs + (warp * 16 - rd * XR + g) * LDX;
      const half* rb = ra + 8 * LDX;
#pragma unroll
      for (int ks = 0; ks < C / 32; ++ks) {
        int k = ks * 32 + tig * 4;
        xa[ks][0] = f8x4(ra + k); xa[ks][1] = f8x4(rb + k); xa[ks][2] = f8x4(ra + k + 16); xa[ks][3] = f8x4(rb + k + 16);
      }
    }
    __syncthreads();
  }
  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    cpWait<0>();
    __syncthreads();
    if (j + 1 < chunks) issue(j + 1, st ^ 1);
    const unsigned char* Wa = stages + st * STAGE;
    const unsigned char* Wb = Wa + NC * LDW;
    float ha[NC / 8][4] = {}, hb[NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < C / 32; ++ks) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        // one ldmatrix.x4 for both halves fragments: matrix m (lanes 8m..8m+7 address its rows) is the a (m < 2) or b
        // half, k bytes [0, 16) or [16, 32) of the step - a lane then holds row g, bytes tig*4.. of each: B fragments
        const int m = lane >> 3;
        const unsigned char* src = (m < 2 ? Wa : Wb) + (nt * 8 + (lane & 7)) * LDW + ks * 32 + (m & 1) * 16;
        uint32_t f[4];
        ldsm4(f, reinterpret_cast<const half*>(src));
        mma8(ha[nt], xa[ks], f[0], f[1]);
        mma8(hb[nt], xa[ks], f[2], f[3]);
      }
    }
    // the chunk's gated 16 x NC tile through the warp's staging, then one 16-byte store a lane (rows of NC bytes)
    unsigned char* Os = shm + 2 * STAGE + (size_t)warp * 16 * LDO;
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      auto gate = [&](int e) { float va = ha[nt][e] * invS, vb = hb[nt][e] * invS; return va * sigmH(va) * vb; };
      int c = nt * 8 + tig * 2;
      *reinterpret_cast<__nv_fp8x2_e4m3*>(Os + g * LDO + c) = __nv_fp8x2_e4m3(make_float2(gate(0), gate(1)));
      *reinterpret_cast<__nv_fp8x2_e4m3*>(Os + (g + 8) * LDO + c) = __nv_fp8x2_e4m3(make_float2(gate(2), gate(3)));
    }
    __syncwarp();
    {
      static_assert(NC == 32, "a lane stores 16 of a row's 32 bytes");
      const int orow = lane >> 1, ocol = (lane & 1) * 16;
      const size_t row = row0 + warp * 16 + orow;
      if (row < rows) *reinterpret_cast<uint4*>(gated + row * I + j * NC + ocol) = *reinterpret_cast<const uint4*>(Os + orow * LDO + ocol);
    }
    __syncwarp();
  }
}
}  // namespace tf8
