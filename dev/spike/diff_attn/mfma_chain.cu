// Does an f16 MFMA chain on gfx950 give the right sum when a v_mfma_f32_16x16x16_f16 accumulates directly onto a
// v_mfma_f32_16x16x32_f16's result (and the other orders)? Each lane checks its D against an exact host sum.
// Inputs are small integers, so every product and sum is exact in f32. Prints mismatches per variant.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f4 __attribute__((ext_vector_type(4)));

constexpr int REPS = 64;   // independent chains a wavefront, in flight together

// variant 0: x32 then x16 on its result; 1: x16 then x32; 2: x16 then x16; 3: x32 then x32 (the second zero-padded);
// 4: as 0 with 16 wait states between the two
template <int V>
__global__ void chainK(const _Float16* a, const _Float16* b, float* out) {
  const int l = threadIdx.x, p = l & 15, g = l >> 4;
  f4 acc[REPS];
#pragma unroll
  for (int r = 0; r < REPS; ++r) {
    const _Float16* A = a + r * 16 * 48;   // A[r]: 16 rows x 48 k
    const _Float16* B = b + r * 16 * 48;   // B[r]^T: 16 columns x 48 k
    h8 a8, b8; h4 a4, b4;
    for (int j = 0; j < 8; ++j) { a8[j] = A[p * 48 + 8 * g + j]; b8[j] = B[p * 48 + 8 * g + j]; }
    for (int j = 0; j < 4; ++j) { a4[j] = A[p * 48 + 32 + 4 * g + j]; b4[j] = B[p * 48 + 32 + 4 * g + j]; }
    f4 d = {};
    if constexpr (V == 0) { d = __builtin_amdgcn_mfma_f32_16x16x32_f16(a8, b8, d, 0, 0, 0); d = __builtin_amdgcn_mfma_f32_16x16x16f16(a4, b4, d, 0, 0, 0); }
    if constexpr (V == 1) { d = __builtin_amdgcn_mfma_f32_16x16x16f16(a4, b4, d, 0, 0, 0); d = __builtin_amdgcn_mfma_f32_16x16x32_f16(a8, b8, d, 0, 0, 0); }
    if constexpr (V == 2) {
      d = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_shufflevector(a8, a8, 0, 1, 2, 3), __builtin_shufflevector(b8, b8, 0, 1, 2, 3), d, 0, 0, 0);
      d = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_shufflevector(a8, a8, 4, 5, 6, 7), __builtin_shufflevector(b8, b8, 4, 5, 6, 7), d, 0, 0, 0);
      d = __builtin_amdgcn_mfma_f32_16x16x16f16(a4, b4, d, 0, 0, 0);
    }
    if constexpr (V == 3) {
      const h4 z = {};
      d = __builtin_amdgcn_mfma_f32_16x16x32_f16(a8, b8, d, 0, 0, 0);
      d = __builtin_amdgcn_mfma_f32_16x16x32_f16(__builtin_shufflevector(a4, z, 0, 1, 2, 3, 4, 5, 6, 7),
                                                 __builtin_shufflevector(b4, z, 0, 1, 2, 3, 4, 5, 6, 7), d, 0, 0, 0);
    }
    if constexpr (V == 4) {
      d = __builtin_amdgcn_mfma_f32_16x16x32_f16(a8, b8, d, 0, 0, 0);
      __builtin_amdgcn_sched_barrier(0);
      asm volatile("s_nop 7\n\ts_nop 7" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
      d = __builtin_amdgcn_mfma_f32_16x16x16f16(a4, b4, d, 0, 0, 0);
    }
    acc[r] = d;
  }
#pragma unroll
  for (int r = 0; r < REPS; ++r)
    for (int i = 0; i < 4; ++i) out[(r * 16 + 4 * g + i) * 16 + p] = acc[r][i];   // D[row 4g+i][col p]
}

#define HK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

int main() {
  const size_t n = (size_t)REPS * 16 * 48;
  std::vector<_Float16> a(n), b(n);
  srand(1);
  for (size_t i = 0; i < n; ++i) { a[i] = (_Float16)(rand() % 7 - 3); b[i] = (_Float16)(rand() % 7 - 3); }
  std::vector<float> want((size_t)REPS * 256);
  for (int r = 0; r < REPS; ++r)
    for (int i = 0; i < 16; ++i)
      for (int j = 0; j < 16; ++j) {
        float s = 0;
        for (int k = 0; k < 48; ++k) s += (float)a[r * 768 + i * 48 + k] * (float)b[r * 768 + j * 48 + k];
        want[(r * 16 + i) * 16 + j] = s;
      }
  _Float16 *da, *db; float* dout;
  HK(hipMalloc(&da, n * 2)); HK(hipMalloc(&db, n * 2)); HK(hipMalloc(&dout, want.size() * 4));
  HK(hipMemcpy(da, a.data(), n * 2, hipMemcpyHostToDevice)); HK(hipMemcpy(db, b.data(), n * 2, hipMemcpyHostToDevice));
  const char* names[] = {"x32 then x16", "x16 then x32", "x16 x16 x16", "x32 then padded x32", "x32, 16 nops, x16"};
  int bad = 0;
  for (int v = 0; v < 5; ++v) {
    for (int trial = 0; trial < 5; ++trial) {
      HK(hipMemset(dout, 0xff, want.size() * 4));
      if (v == 0) chainK<0><<<1, 64>>>(da, db, dout);
      if (v == 1) chainK<1><<<1, 64>>>(da, db, dout);
      if (v == 2) chainK<2><<<1, 64>>>(da, db, dout);
      if (v == 3) chainK<3><<<1, 64>>>(da, db, dout);
      if (v == 4) chainK<4><<<1, 64>>>(da, db, dout);
      HK(hipGetLastError()); HK(hipDeviceSynchronize());
      std::vector<float> got(want.size());
      HK(hipMemcpy(got.data(), dout, got.size() * 4, hipMemcpyDeviceToHost));
      int wrong = 0;
      for (size_t i = 0; i < got.size(); ++i) wrong += got[i] != want[i];
      printf("%-22s trial %d: %d of %zu wrong\n", names[v], trial, wrong, got.size());
      bad += wrong != 0;
    }
  }
  printf("PROBE %s\n", bad ? "MISMATCH" : "all exact");
  return 0;
}
