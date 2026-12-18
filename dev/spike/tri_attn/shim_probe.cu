// Throughput of the pieces flashGrid2R is built from on CDNA, against the native MFMA they stand in for:
//   shim-f16acc  mma16816h  (af3/src/flash.cuh): the scores' m16n8k16 with an f16 accumulator, through lfMfma16816
//   shim-f32acc  mma16816   : the P V m16n8k16 with an f32 accumulator, through lfMfma16816
//   mfma16x16x16 one v_mfma_f32_16x16x16_f16, the same FLOPs a wavefront as one shim call (2 warps x m16n8k16)
//   mfma16x16x32 one v_mfma_f32_16x16x32_f16 (gfx950), twice the FLOPs
//   ldsm4, ldsm4t the ldmatrix emulations (four 32-bit LDS reads + four shuffles; eight 16-bit reads + eight shuffles)
// Each wavefront runs ITERS calls over NACC independent accumulators, inputs perturbed every call so nothing is hoisted.
// Reported: device-wide wavefront-calls per second, and SIMD cycles a call (time x clock x SIMDs / calls).
#include "../../../af3/src/flash.cuh"
#include "reference.cuh"

constexpr int ITERS = 2048, NACC = 8, BLOCK = 256;
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef _Float16 f16x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ f16x4 f16x4Of(uint32_t lo, uint32_t hi) {
  union { uint32_t u[2]; f16x4 h; } x; x.u[0] = lo; x.u[1] = hi; return x.h;
}

__global__ void __launch_bounds__(BLOCK) shimF16K(uint32_t* sink, uint32_t seed) {
  uint32_t a[4] = {seed ^ threadIdx.x, seed + 3 * threadIdx.x, seed * 5, seed ^ 0x3C003C00u}, b0 = seed + threadIdx.x, b1 = ~seed;
  uint32_t acc[NACC][2] = {};
  for (int i = 0; i < ITERS; i += NACC) {
#pragma unroll
    for (int c = 0; c < NACC; ++c) { a[0] ^= i + c; b0 += i; mma16816h(acc[c], a, b0, b1); }
  }
  uint32_t x = 0;
  for (int c = 0; c < NACC; ++c) x ^= acc[c][0] ^ acc[c][1];
  if (x == seed) sink[threadIdx.x] = x;
}
__global__ void __launch_bounds__(BLOCK) shimF32K(uint32_t* sink, uint32_t seed) {
  uint32_t a[4] = {seed ^ threadIdx.x, seed + 3 * threadIdx.x, seed * 5, seed ^ 0x3C003C00u}, b0 = seed + threadIdx.x, b1 = ~seed;
  float acc[NACC][4] = {};
  for (int i = 0; i < ITERS; i += NACC) {
#pragma unroll
    for (int c = 0; c < NACC; ++c) { a[0] ^= i + c; b0 += i; mma16816(acc[c], a, b0, b1); }
  }
  float x = 0;
  for (int c = 0; c < NACC; ++c) x += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
  if (x == (float)seed) sink[threadIdx.x] = 1;
}
__global__ void __launch_bounds__(BLOCK) native16K(uint32_t* sink, uint32_t seed) {
  uint32_t a0 = seed ^ threadIdx.x, a1 = seed * 5, b0 = seed + threadIdx.x, b1 = ~seed;
  f32x4 acc[NACC] = {};
  for (int i = 0; i < ITERS; i += NACC) {
#pragma unroll
    for (int c = 0; c < NACC; ++c) {
      a0 ^= i + c; b0 += i;
      acc[c] = __builtin_amdgcn_mfma_f32_16x16x16f16(f16x4Of(a0, a1), f16x4Of(b0, b1), acc[c], 0, 0, 0);
    }
  }
  float x = 0;
  for (int c = 0; c < NACC; ++c) x += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
  if (x == (float)seed) sink[threadIdx.x] = 1;
}
#if defined(__gfx950__) || !defined(__HIP_DEVICE_COMPILE__)
typedef _Float16 half8v __attribute__((ext_vector_type(8)));
__global__ void __launch_bounds__(BLOCK) native32K(uint32_t* sink, uint32_t seed) {
  union { uint32_t u[4]; half8v h; } a = {{seed ^ threadIdx.x, seed * 5, seed, seed}}, b = {{seed + threadIdx.x, ~seed, seed, seed}};
  f32x4 acc[NACC] = {};
  for (int i = 0; i < ITERS; i += NACC) {
#pragma unroll
    for (int c = 0; c < NACC; ++c) {
      a.u[0] ^= i + c; b.u[0] += i;
#if defined(__gfx950__)
      acc[c] = __builtin_amdgcn_mfma_f32_16x16x32_f16(a.h, b.h, acc[c], 0, 0, 0);
#endif
    }
  }
  float x = 0;
  for (int c = 0; c < NACC; ++c) x += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
  if (x == (float)seed) sink[threadIdx.x] = 1;
}
#endif
template <bool TRANS> __global__ void __launch_bounds__(BLOCK) ldsmK(uint32_t* sink, uint32_t seed) {
  __shared__ __align__(16) half tile[BLOCK / 32][64 * 32];       // a warp's own 64 rows x 32 halves (a K or V tile)
  half* t = tile[threadIdx.x / 32];
  for (int e = threadIdx.x % 32; e < 64 * 32; e += 32) t[e] = __float2half((float)(e ^ seed));
  __syncthreads();
  const int lane = threadIdx.x & 31;
  uint32_t x = 0;
  for (int i = 0; i < ITERS; ++i) {
    uint32_t r[4];
    const int row = ((i * 8) & 56) + (lane & 7), col = ((lane >> 3) * 8) ^ ((i & 3) << 3);
    if constexpr (TRANS) ldsm4t(r, t + row * 32 + col); else ldsm4(r, t + row * 32 + col);
    x ^= r[0] ^ r[1] ^ r[2] ^ r[3];
  }
  if (x == seed) sink[threadIdx.x] = x;
}

template <class K> static void probe(const char* name, K kernel, int blocksPerCu, const hipDeviceProp_t& prop, uint32_t* sink) {
  const int blocks = prop.multiProcessorCount * blocksPerCu, wavesPerBlock = BLOCK / prop.warpSize;
  hipEvent_t e0, e1;
  HK(hipEventCreate(&e0)); HK(hipEventCreate(&e1));
  kernel<<<blocks, BLOCK>>>(sink, 1);     // warm-up
  HK(hipGetLastError());
  float best = 1e30f;
  for (int r = 0; r < 5; ++r) {
    HK(hipEventRecord(e0, 0));
    kernel<<<blocks, BLOCK>>>(sink, 2 + r);
    HK(hipEventRecord(e1, 0));
    HK(hipEventSynchronize(e1));
    float ms; HK(hipEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms);
  }
  const double calls = (double)blocks * wavesPerBlock * ITERS, simds = prop.multiProcessorCount * 4.0;
  const double cycles = best * 1e-3 * prop.clockRate * 1e3 * simds / calls;
  printf("PROBE %-13s waves/SIMD %2d: %8.3f ms  %.3e wave-calls/s  %6.2f SIMD cycles a call\n", name,
         blocksPerCu * wavesPerBlock / 4, best, calls / (best * 1e-3), cycles);
  HK(hipEventDestroy(e0)); HK(hipEventDestroy(e1));
}

int main() {
  hipDeviceProp_t prop;
  HK(hipGetDeviceProperties(&prop, 0));
  printf("device %s (%s), %d CUs, clock %.0f MHz, wave %d; ITERS %d, NACC %d, %d threads a block\n", prop.name,
         prop.gcnArchName, prop.multiProcessorCount, prop.clockRate / 1e3, prop.warpSize, ITERS, NACC, BLOCK);
  uint32_t* sink;
  HK(hipMalloc(&sink, BLOCK * sizeof(uint32_t)));
  for (int bpc : {2, 8}) {
    probe("shim-f16acc", shimF16K, bpc, prop, sink);
    probe("shim-f32acc", shimF32K, bpc, prop, sink);
    probe("mfma16x16x16", native16K, bpc, prop, sink);
    if (strstr(prop.gcnArchName, "gfx950")) probe("mfma16x16x32", native32K, bpc, prop, sink);
    probe("ldsm4", ldsmK<false>, bpc, prop, sink);
    probe("ldsm4t", ldsmK<true>, bpc, prop, sink);
  }
  return 0;
}
