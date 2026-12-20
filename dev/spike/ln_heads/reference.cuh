// Inputs, the fp64 reference and the error metrics for the pair-logit projection harness (bench.cu). Everything that
// touches the rows runs on the GPU: a 4967-token pair is 24.7 M rows.
#pragma once
#include "ln_heads.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define HK(x)                                                                                        \
  do {                                                                                               \
    hipError_t e_ = (x);                                                                             \
    if (e_ != hipSuccess) {                                                                          \
      fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));             \
      exit(1);                                                                                       \
    }                                                                                                \
  } while (0)

constexpr double LN_EPS = 1e-5;   // cf-af3's LayerNorm (fusedtriangle.cuh, lnRowsToShared)
constexpr int LH_C = 128, LH_N = 16;

// counter-based normal deviates (splitmix64, Box-Muller): the same inputs for a seed on any launch geometry
__host__ __device__ inline uint64_t mix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
__host__ __device__ inline float normalAt(uint64_t seed, uint64_t i) {
  const uint64_t h = mix64(seed * 0x2545F4914F6CDD1Dull + i);
  const float u1 = ((h >> 40) + 1) * (1.f / 16777217.f), u2 = ((h >> 16) & 0xFFFFFF) * (1.f / 16777216.f);
  return sqrtf(-2.f * logf(u1)) * cosf(6.2831853f * u2);
}
__host__ __device__ inline float bf16ToFloat(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
__host__ __device__ inline uint16_t floatToBf16(float f) {   // round to nearest even; NaN stays NaN
  uint32_t u;
  memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}
__device__ inline double xAt(const void* x, bool bf16, size_t i) {
  return bf16 ? (double)bf16ToFloat(reinterpret_cast<const uint16_t*>(x)[i]) : (double)reinterpret_cast<const float*>(x)[i];
}

// The generated rows. Case "normal": x[r][c] = mean_r + spread_c * N(0, 1) * scale, with a per-row mean of 3 scale
// N(0, 1), so that the LayerNorm's mean subtraction cancels; "wide": as normal with every 13th channel 30 times larger;
// "constant": every channel of a row equal (zero variance: the output is the offset's projection). Rows [rows, total)
// are NaN, Inf and -Inf in turn.
enum class Case { Normal, Wide, Constant };
__global__ void fillRowsK(void* x, bool bf16, size_t rows, size_t total, Case cs, float scale, uint64_t seed) {
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < total * LH_C; e += (size_t)gridDim.x * blockDim.x) {
    const size_t r = e / LH_C;
    const int c = (int)(e % LH_C);
    float v;
    if (r >= rows) {
      v = e % 3 == 0 ? NAN : e % 3 == 1 ? INFINITY : -INFINITY;
    } else {
      const float mean = 3.f * scale * normalAt(seed ^ 0x5151, r);
      const float spread = (cs == Case::Wide && c % 13 == 0) ? 30.f : 1.f + 0.5f * fabsf(normalAt(seed ^ 0x77, c));
      v = cs == Case::Constant ? mean : mean + spread * scale * normalAt(seed, e);
    }
    if (bf16) reinterpret_cast<uint16_t*>(x)[e] = floatToBf16(v);
    else reinterpret_cast<float*>(x)[e] = v;
  }
}
__global__ void fillFloatK(float* p, size_t count, float mean, float sd, uint64_t seed) {
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < count; e += (size_t)gridDim.x * blockDim.x)
    p[e] = mean + sd * normalAt(seed, e);
}

// The error statistics of one output against the fp64 reference (exact, and with the LayerNorm's output rounded to
// f16 as the kernels store it) and against another output
struct ErrStats {
  double errSq, refSq, err16Sq, maxErr, maxErr16, maxRef, diffSq, maxDiff;
  unsigned long long nonFinite, diffBits;
};
__device__ inline void atomicMaxPos(double* p, double v) {   // (non-negative doubles order as their bits)
  atomicMax(reinterpret_cast<unsigned long long*>(p), (unsigned long long)__double_as_longlong(v));
}
// A thread a row: its fp64 reference for all N heads, compared with out (and with other, unless null)
__global__ void __launch_bounds__(256) compareK(LnHeadsArgs a, const float* out, const float* other, ErrStats* st) {
  __shared__ double w[LH_C * LH_N];
  for (int i = threadIdx.x; i < LH_C * LH_N; i += blockDim.x) w[i] = (double)__half2float(a.w[i]);
  __syncthreads();
  double errSq = 0, refSq = 0, err16Sq = 0, maxErr = 0, maxErr16 = 0, maxRef = 0, diffSq = 0, maxDiff = 0;
  unsigned long long nonFinite = 0, diffBits = 0;
  for (size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x; r < a.rows; r += (size_t)gridDim.x * blockDim.x) {
    double mean = 0, var = 0;
    for (int c = 0; c < LH_C; ++c) mean += xAt(a.x, a.pairBf16, r * LH_C + c);
    mean /= LH_C;
    for (int c = 0; c < LH_C; ++c) { const double d = xAt(a.x, a.pairBf16, r * LH_C + c) - mean; var += d * d; }
    const double inv = 1.0 / sqrt(var / LH_C + LN_EPS);
    double ref[LH_N] = {}, ref16[LH_N] = {};
    for (int c = 0; c < LH_C; ++c) {
      const double ln = (xAt(a.x, a.pairBf16, r * LH_C + c) - mean) * inv * a.lnScale[c] + a.lnOffset[c];
      const double ln16 = (double)__half2float(__float2half((float)ln));
      for (int h = 0; h < LH_N; ++h) { ref[h] += ln * w[c * LH_N + h]; ref16[h] += ln16 * w[c * LH_N + h]; }
    }
    const double rb = a.rowBias ? a.rowBias[r] : 0.0;
    for (int h = 0; h < LH_N; ++h) {
      const float o = out[(size_t)h * a.rows + r];
      const double e = (double)o - (ref[h] + rb), e16 = (double)o - (ref16[h] + rb);
      if (!isfinite(o)) ++nonFinite;
      errSq += e * e; err16Sq += e16 * e16; refSq += (ref[h] + rb) * (ref[h] + rb);
      maxErr = fmax(maxErr, fabs(e)); maxErr16 = fmax(maxErr16, fabs(e16)); maxRef = fmax(maxRef, fabs(ref[h] + rb));
      if (other) {
        const float p = other[(size_t)h * a.rows + r];
        const double d = (double)o - (double)p;
        diffSq += d * d; maxDiff = fmax(maxDiff, fabs(d));
        diffBits += __float_as_uint(o) != __float_as_uint(p);
      }
    }
  }
  atomicAdd(&st->errSq, errSq); atomicAdd(&st->refSq, refSq); atomicAdd(&st->err16Sq, err16Sq); atomicAdd(&st->diffSq, diffSq);
  atomicMaxPos(&st->maxErr, maxErr); atomicMaxPos(&st->maxErr16, maxErr16); atomicMaxPos(&st->maxRef, maxRef);
  atomicMaxPos(&st->maxDiff, maxDiff);
  atomicAdd(&st->nonFinite, nonFinite); atomicAdd(&st->diffBits, diffBits);
}

inline std::vector<char> readFile(const std::string& path, bool optional = false) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) {
    if (optional) return {};
    fprintf(stderr, "cannot open %s\n", path.c_str());
    exit(1);
  }
  std::vector<char> v;
  if (fseek(f, 0, SEEK_END) != 0) { fprintf(stderr, "cannot seek %s\n", path.c_str()); exit(1); }
  v.resize((size_t)ftell(f));
  rewind(f);
  if (fread(v.data(), 1, v.size(), f) != v.size()) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
  fclose(f);
  return v;
}
template <class T>
inline std::vector<T> readAs(const std::string& path, size_t count) {
  const std::vector<char> raw = readFile(path);
  if (raw.size() != count * sizeof(T)) {
    fprintf(stderr, "%s: %zu bytes, expected %zu\n", path.c_str(), raw.size(), count * sizeof(T));
    exit(1);
  }
  std::vector<T> v(count);
  memcpy(v.data(), raw.data(), raw.size());
  return v;
}

// A dump (af3/src/fusedtriangle.cuh, dumpLnHeads): meta.txt "rows C N dtype callRows rowBias"; x.{bf16,f32} [rows][C];
// scale.f32, offset.f32 [C]; w.f16 [C][N]; rowbias.f32 [rows] when rowBias
struct LnHeadsDump {
  size_t rows = 0, callRows = 0;
  bool bf16 = true, hasRowBias = false;
  std::vector<char> x;
  std::vector<float> scale, offset, rowBias;
  std::vector<__half> w;
};
inline LnHeadsDump readLnHeadsDump(const std::string& dir) {
  LnHeadsDump d;
  const std::vector<char> meta = readFile(dir + "/meta.txt");
  char type[16] = {};
  int C = 0, N = 0, rb = 0;
  if (sscanf(std::string(meta.begin(), meta.end()).c_str(), "%zu %d %d %15s %zu %d", &d.rows, &C, &N, type, &d.callRows,
             &rb) != 6 || C != LH_C || N != LH_N || (strcmp(type, "bf16") && strcmp(type, "f32"))) {
    fprintf(stderr, "%s/meta.txt: expected \"rows 128 16 bf16|f32 callRows rowBias\"\n", dir.c_str());
    exit(1);
  }
  d.bf16 = !strcmp(type, "bf16");
  d.hasRowBias = rb;
  d.x = readFile(dir + (d.bf16 ? "/x.bf16" : "/x.f32"));
  if (d.x.size() != d.rows * LH_C * (d.bf16 ? 2 : 4)) { fprintf(stderr, "%s: x size mismatch\n", dir.c_str()); exit(1); }
  d.scale = readAs<float>(dir + "/scale.f32", LH_C);
  d.offset = readAs<float>(dir + "/offset.f32", LH_C);
  d.w = readAs<__half>(dir + "/w.f16", (size_t)LH_C * LH_N);
  if (d.hasRowBias) d.rowBias = readAs<float>(dir + "/rowbias.f32", d.rows);
  return d;
}
