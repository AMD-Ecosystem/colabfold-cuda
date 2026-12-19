// How exactly do gfx950's f16 MFMAs (v_mfma_f32_16x16x32_f16, v_mfma_f32_16x16x16_f16) add their products and the C
// operand? Each problem is one 16x16 output tile, D = A B + C, on one wavefront; the host compares every element of D
// with the exact sum (f16 products are exact in double, and so is a sum of 33 of them at these exponent ranges) rounded
// once to f32 (round to nearest even), and reports matches, ulp differences and the mean signed error.
//
// Then a chain over K = 128 (four 32-deep or eight 16-deep MFMAs): through C, against each MFMA from zero and the
// results added in f32, relative RMS error against the exact dot product over many random rows.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f4 __attribute__((ext_vector_type(4)));

#define HK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

constexpr int K = 128;   // the chain's depth; the single-MFMA tests use its first 32 (or 16)

// Problem b: A [16][K] (row-major), Bt [16][K] (B transposed: column p's k values), C [16][16]. MODE:
//   0: D = mfma32(A[:, 0:32], B, C)          1: D = mfma16(A[:, 0:16], B, C)
//   2: K = 128 through C with 32-deep         3: K = 128 from zero, each 32-deep result added in f32
//   4: K = 128 through C with 16-deep         5: K = 128 from zero, each 16-deep result added in f32
template <int MODE>
__global__ void probeK(const _Float16* A, const _Float16* Bt, const float* Cin, float* D) {
  const int l = threadIdx.x, p = l & 15, g = l >> 4;
  const _Float16* a = A + (size_t)blockIdx.x * 16 * K + p * K;
  const _Float16* b = Bt + (size_t)blockIdx.x * 16 * K + p * K;
  f4 c;
  for (int i = 0; i < 4; ++i) c[i] = Cin[(size_t)blockIdx.x * 256 + (4 * g + i) * 16 + p];
  auto a8 = [&](int kb) { h8 v; for (int j = 0; j < 8; ++j) v[j] = a[32 * kb + 8 * g + j]; return v; };
  auto b8 = [&](int kb) { h8 v; for (int j = 0; j < 8; ++j) v[j] = b[32 * kb + 8 * g + j]; return v; };
  auto a4 = [&](int k16) { h4 v; for (int j = 0; j < 4; ++j) v[j] = a[16 * k16 + 4 * g + j]; return v; };
  auto b4 = [&](int k16) { h4 v; for (int j = 0; j < 4; ++j) v[j] = b[16 * k16 + 4 * g + j]; return v; };
  const f4 z = {};
  f4 d = c;
  if constexpr (MODE == 0) d = __builtin_amdgcn_mfma_f32_16x16x32_f16(a8(0), b8(0), c, 0, 0, 0);
  if constexpr (MODE == 1) d = __builtin_amdgcn_mfma_f32_16x16x16f16(a4(0), b4(0), c, 0, 0, 0);
  if constexpr (MODE == 2) for (int kb = 0; kb < K / 32; ++kb) d = __builtin_amdgcn_mfma_f32_16x16x32_f16(a8(kb), b8(kb), d, 0, 0, 0);
  if constexpr (MODE == 3) for (int kb = 0; kb < K / 32; ++kb) d += __builtin_amdgcn_mfma_f32_16x16x32_f16(a8(kb), b8(kb), z, 0, 0, 0);
  if constexpr (MODE == 4) for (int k = 0; k < K / 16; ++k) d = __builtin_amdgcn_mfma_f32_16x16x16f16(a4(k), b4(k), d, 0, 0, 0);
  if constexpr (MODE == 5) for (int k = 0; k < K / 16; ++k) d += __builtin_amdgcn_mfma_f32_16x16x16f16(a4(k), b4(k), z, 0, 0, 0);
  for (int i = 0; i < 4; ++i) D[(size_t)blockIdx.x * 256 + (4 * g + i) * 16 + p] = d[i];
}

struct Problems {
  int count;
  std::vector<_Float16> A, Bt;
  std::vector<float> C;
  explicit Problems(int n) : count(n), A((size_t)n * 16 * K, (_Float16)0), Bt((size_t)n * 16 * K, (_Float16)0), C((size_t)n * 256, 0.f) {}
  _Float16& a(int b, int r, int k) { return A[((size_t)b * 16 + r) * K + k]; }
  _Float16& bt(int b, int col, int k) { return Bt[((size_t)b * 16 + col) * K + k]; }
  float& c(int b, int r, int col) { return C[(size_t)b * 256 + r * 16 + col]; }
};

static std::vector<float> run(int mode, Problems& P) {
  _Float16 *dA, *dB;
  float *dC, *dD;
  const size_t na = P.A.size() * 2, nc = P.C.size() * 4;
  HK(hipMalloc(&dA, na)); HK(hipMalloc(&dB, na)); HK(hipMalloc(&dC, nc)); HK(hipMalloc(&dD, nc));
  HK(hipMemcpy(dA, P.A.data(), na, hipMemcpyHostToDevice)); HK(hipMemcpy(dB, P.Bt.data(), na, hipMemcpyHostToDevice));
  HK(hipMemcpy(dC, P.C.data(), nc, hipMemcpyHostToDevice));
  switch (mode) {
    case 0: probeK<0><<<P.count, 64>>>(dA, dB, dC, dD); break;
    case 1: probeK<1><<<P.count, 64>>>(dA, dB, dC, dD); break;
    case 2: probeK<2><<<P.count, 64>>>(dA, dB, dC, dD); break;
    case 3: probeK<3><<<P.count, 64>>>(dA, dB, dC, dD); break;
    case 4: probeK<4><<<P.count, 64>>>(dA, dB, dC, dD); break;
    default: probeK<5><<<P.count, 64>>>(dA, dB, dC, dD); break;
  }
  HK(hipGetLastError());
  std::vector<float> D(P.C.size());
  HK(hipMemcpy(D.data(), dD, nc, hipMemcpyDeviceToHost));
  HK(hipFree(dA)); HK(hipFree(dB)); HK(hipFree(dC)); HK(hipFree(dD));
  return D;
}
static double exact(Problems& P, int b, int r, int col, int k0, int k1, bool withC) {
  double s = withC ? (double)P.c(b, r, col) : 0.0;
  for (int k = k0; k < k1; ++k) s += (double)(float)P.a(b, r, k) * (double)(float)P.bt(b, col, k);
  return s;
}
static int64_t ordered(float f) {   // floats as integers in their order, so differences count ulps
  int32_t i;
  memcpy(&i, &f, 4);
  return i < 0 ? -(int64_t)(i & 0x7fffffff) : (int64_t)i;
}
// one MFMA (mode 0: 32 deep, 1: 16 deep) against the exact sum rounded once
static void single(const char* name, Problems& P, int mode) {
  const int depth = mode == 0 ? 32 : 16;
  const std::vector<float> D = run(mode, P);
  long n = 0, same = 0, off1 = 0, more = 0;
  double bias = 0, maxUlp = 0;
  for (int b = 0; b < P.count; ++b)
    for (int r = 0; r < 16; ++r)
      for (int col = 0; col < 16; ++col) {
        const double e = exact(P, b, r, col, 0, depth, true);
        const float rn = (float)e, d = D[(size_t)b * 256 + r * 16 + col];
        const int64_t u = ordered(d) - ordered(rn);
        ++n; same += u == 0; off1 += std::llabs(u) == 1; more += std::llabs(u) > 1;
        bias += (double)d - e;
        maxUlp = std::fmax(maxUlp, (double)std::llabs(u));
      }
  printf("SINGLE %-44s %s: %ld elements, %ld equal to the exact sum rounded once, %ld 1 ulp off, %ld more (max %.0f ulp); "
         "mean signed error %.3e\n", name, mode == 0 ? "x32" : "x16", n, same, off1, more, maxUlp, bias / n);
}

int main() {
  hipDeviceProp_t prop;
  HK(hipGetDeviceProperties(&prop, 0));
  printf("device %s (%s)\n", prop.name, prop.gcnArchName);
  std::mt19937_64 rng(1);
  std::normal_distribution<float> N(0.f, 1.f);
  const int NP = 512;

  // T1: random products, C = 0 (the dot product alone)
  {
    Problems P(NP);
    for (int b = 0; b < NP; ++b) for (int r = 0; r < 16; ++r) for (int k = 0; k < K; ++k) { P.a(b, r, k) = (_Float16)N(rng); P.bt(b, r, k) = (_Float16)N(rng); }
    single("random A, B; C = 0", P, 0); single("random A, B; C = 0", P, 1);
    for (int b = 0; b < NP; ++b) for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c) P.c(b, r, c) = 64.f * N(rng);
    single("random A, B; C = 64 N(0,1)", P, 0); single("random A, B; C = 64 N(0,1)", P, 1);
    for (int b = 0; b < NP; ++b) for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c) P.c(b, r, c) = 4096.f * N(rng);
    single("random A, B; C = 4096 N(0,1)", P, 0); single("random A, B; C = 4096 N(0,1)", P, 1);
  }
  // Known-answer cases: a small addend to a large C (round to nearest against truncation), many small products whose
  // sum is one ulp of C, and a sum just above a rounding tie
  {
    struct Case { const char* name; float c; int count; float av, bv; };
    const Case cases[] = {
      {"C = 1, one product +0.75 ulp(1)", 1.f, 1, 0x1p-12f, 0.75f * 0x1p-11f},
      {"C = 1, 16 products of 2^-27 (sum 1 ulp(1))", 1.f, 16, 0x1p-14f, 0x1p-13f},
      {"C = 1, 32 products of 2^-28 (sum 1 ulp(1))", 1.f, 32, 0x1p-14f, 0x1p-14f},
      {"C = 1, one product -0.75 ulp(1)", 1.f, 1, -0x1p-12f, 0.75f * 0x1p-11f},
      {"C = 2^20, one product 0.75 ulp(2^20)", 1048576.f, 1, 0.375f, 0.25f},
      {"C = 0, products 1, 2^-24, 2^-30 (just above a tie)", 0.f, 3, 1.f, 1.f},
    };
    for (const Case& cs : cases) {
      Problems P(4);
      for (int b = 0; b < 4; ++b) for (int r = 0; r < 16; ++r) {
        for (int k = 0; k < cs.count; ++k) { P.a(b, r, k) = (_Float16)cs.av; P.bt(b, r, k) = (_Float16)cs.bv; }
        for (int c = 0; c < 16; ++c) P.c(b, r, c) = cs.c;
      }
      if (cs.count == 3)   // 1 x 1 + 2^-12 x 2^-12 + 2^-15 x 2^-15: round to nearest gives 1 + 2^-23, without the last bit a tie
        for (int b = 0; b < 4; ++b) for (int r = 0; r < 16; ++r) {
          P.a(b, r, 1) = (_Float16)0x1p-12f; P.bt(b, r, 1) = (_Float16)0x1p-12f;
          P.a(b, r, 2) = (_Float16)0x1p-15f; P.bt(b, r, 2) = (_Float16)0x1p-15f;
        }
      single(cs.name, P, 0); single(cs.name, P, 1);
      const std::vector<float> D = run(0, P);
      printf("  x32 D[0][0] = %.10e (exact %.10e)\n", D[0], exact(P, 0, 0, 0, 0, 32, true));
    }
  }
  // T5: K = 128 chains on random inputs: through C against from zero, relative RMS error against the exact dot product
  {
    const int NC = 2048;
    for (float scale : {1.f, 30.f}) {
      Problems P(NC);
      for (int b = 0; b < NC; ++b) for (int r = 0; r < 16; ++r) for (int k = 0; k < K; ++k) {
        P.a(b, r, k) = (_Float16)(N(rng) * (k % 17 == 0 ? scale : 1.f)); P.bt(b, r, k) = (_Float16)(N(rng) / std::sqrt((float)K));
      }
      for (int mode : {2, 3, 4, 5}) {
        const std::vector<float> D = run(mode, P);
        double se = 0, sr = 0, bias = 0;
        for (int b = 0; b < NC; ++b) for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c) {
          const double e = exact(P, b, r, c, 0, K, false), d = D[(size_t)b * 256 + r * 16 + c];
          se += (d - e) * (d - e); sr += e * e; bias += d - e;
        }
        const char* names[] = {"", "", "x32 through C", "x32 from zero + f32 add", "x16 through C", "x16 from zero + f32 add"};
        printf("CHAIN K %d outlier scale %-3g %-24s: relative RMS error %.4e, mean signed error / RMS of the sum %.3e\n", K,
               scale, names[mode], std::sqrt(se / sr), bias / (NC * 256.0) / std::sqrt(sr / (NC * 256.0)));
      }
    }
  }
  return 0;
}
