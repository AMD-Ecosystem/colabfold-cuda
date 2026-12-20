// Inputs, the fp64 reference and the error metrics for the pair transition harness (bench.cu).
#pragma once
#include "transition.h"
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

constexpr double LN_EPS = 1e-5;   // cf-af2's LayerNorm (af3/src/fusedtriangle.cuh, lnRowsToShared)

// The generated inputs: x[r][c] = mean[c] + spread[c] * N(0, 1) * xScale, with a few outlier channels times
// outlierScale; W1 ~ N(0, 1 / C) * w1Scale; W2 ~ N(0, 1 / I) * w2Scale; b1 ~ N(0, 1) * b1Scale, b2 ~ N(0, 1) * b2Scale;
// LayerNorm scale 1 + 0.3 N(0, 1), offset 0.1 N(0, 1)
struct InputScales {
  float xScale, outlierScale, w1Scale, w2Scale, b1Scale, b2Scale;
};
constexpr int OUTLIER_EVERY = 17;   // channels 0, 17, 34, ... are the outliers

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

// x as stored: [rows][C] bf16 (pairBf16) or f32. CONSTANT: every row's channels equal (a zero variance)
__global__ void fillXK(void* x, bool bf16, size_t rows, int C, InputScales s, uint64_t seed, bool constant) {
  const size_t count = rows * C;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
    const int c = (int)(i % C);
    const size_t r = i / C;
    float v;
    if (constant) v = 3.f * normalAt(seed, r * C);
    else {
      const float mean = 0.5f * normalAt(seed + 1, c), spread = 0.5f + fabsf(normalAt(seed + 2, c));
      v = (mean + spread * normalAt(seed, i)) * s.xScale * (c % OUTLIER_EVERY == 0 ? s.outlierScale : 1.f);
    }
    if (bf16) reinterpret_cast<uint16_t*>(x)[i] = floatToBf16(v);
    else reinterpret_cast<float*>(x)[i] = v;
  }
}

struct HostWeights {
  std::vector<float> lnScale, lnOffset, b1, b2;   // b1 [I], b2 [C]
  std::vector<__half> w1, w2;                      // [C][I], [I][C]
};
inline HostWeights makeWeights(int C, int I, const InputScales& s, uint64_t seed, bool zeroW2) {
  HostWeights w;
  w.lnScale.resize(C); w.lnOffset.resize(C); w.w1.resize((size_t)C * I); w.w2.resize((size_t)I * C);
  w.b1.resize(I); w.b2.resize(C);
  for (int j = 0; j < I; ++j) w.b1[j] = s.b1Scale * normalAt(seed + 14, j);
  for (int c = 0; c < C; ++c) w.b2[c] = zeroW2 ? 0.f : s.b2Scale * normalAt(seed + 15, c);
  for (int c = 0; c < C; ++c) {
    w.lnScale[c] = 1.f + 0.3f * normalAt(seed + 10, c);
    w.lnOffset[c] = 0.1f * normalAt(seed + 11, c);
  }
  for (size_t i = 0; i < w.w1.size(); ++i) w.w1[i] = __float2half(normalAt(seed + 12, i) * s.w1Scale / std::sqrt((float)C));
  for (size_t i = 0; i < w.w2.size(); ++i) w.w2[i] = __float2half(zeroW2 ? 0.f : normalAt(seed + 13, i) * s.w2Scale / std::sqrt((float)I));
  return w;
}

// The fp64 transition of one row from its stored values: the update y (out = x + y before rounding)
inline void referenceRow(const double* x, int C, int I, const HostWeights& w, double* y) {
  double mean = 0, var = 0;
  for (int c = 0; c < C; ++c) mean += x[c];
  mean /= C;
  for (int c = 0; c < C; ++c) var += (x[c] - mean) * (x[c] - mean);
  const double inv = 1.0 / std::sqrt(var / C + LN_EPS);
  std::vector<double> xn(C), h(I, 0.0), g(I);
  for (int c = 0; c < C; ++c) xn[c] = (x[c] - mean) * inv * w.lnScale[c] + w.lnOffset[c];
  for (int c = 0; c < C; ++c) {
    const __half* wr = &w.w1[(size_t)c * I];
    for (int j = 0; j < I; ++j) h[j] += xn[c] * (double)__half2float(wr[j]);
  }
  for (int j = 0; j < I; ++j) g[j] = std::max(h[j] + (double)w.b1[j], 0.0);
  for (int c = 0; c < C; ++c) y[c] = w.b2[c];
  for (int j = 0; j < I; ++j) {
    const __half* wr = &w.w2[(size_t)j * C];
    for (int c = 0; c < C; ++c) y[c] += g[j] * (double)__half2float(wr[c]);
  }
}

struct ErrStats {
  double maxAbs = 0, refMaxAbs = 0, relRms = 0, cosine = 0;
  size_t nonFinite = 0, count = 0;
};
inline ErrStats compareToRef(const std::vector<double>& out, const std::vector<double>& ref) {
  ErrStats s; s.count = ref.size();
  double se = 0, sr = 0, so = 0, sor = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double o = out[i], r = ref[i];
    if (!std::isfinite(o)) { ++s.nonFinite; continue; }
    const double d = o - r;
    s.maxAbs = std::fmax(s.maxAbs, std::fabs(d)); s.refMaxAbs = std::fmax(s.refMaxAbs, std::fabs(r));
    se += d * d; sr += r * r; so += o * o; sor += o * r;
  }
  s.relRms = sr > 0 ? std::sqrt(se / sr) : (se > 0 ? INFINITY : 0);
  s.cosine = so > 0 && sr > 0 ? sor / std::sqrt(so * sr) : 1;
  return s;
}

// A dump of one call's inputs from a fold (af2/src/evoformer.cuh, dumpAf2TransitionInputs): DIR/meta.txt
// ("rows C I bf16|f32 rowsOfTheCall"), DIR/x.bf16 or x.f32 ([rows][C]), ln_scale.f32, ln_offset.f32, b2.f32 ([C]),
// b1.f32 ([I]), w1.f16 ([C][I]), w2.f16 ([I][C]), raw little-endian
struct Dump {
  size_t rows = 0, callRows = 0;
  int C = 0, I = 0;
  bool bf16 = false;
  std::vector<char> x;
  HostWeights w;
};
template <class T>
inline void readRaw(const std::string& path, std::vector<T>& v, size_t count) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
  v.resize(count);
  const size_t got = fread(v.data(), sizeof(T), count, f);
  const bool extra = fgetc(f) != EOF;
  fclose(f);
  if (got != count || extra) { fprintf(stderr, "%s: expected exactly %zu values of %zu bytes\n", path.c_str(), count, sizeof(T)); exit(1); }
}
inline Dump readDump(const std::string& dir) {
  Dump d;
  char kind[8] = {};
  FILE* f = fopen((dir + "/meta.txt").c_str(), "r");
  if (!f || fscanf(f, "%zu %d %d %7s %zu", &d.rows, &d.C, &d.I, kind, &d.callRows) != 5) {
    fprintf(stderr, "cannot read %s/meta.txt (rows C I bf16|f32 callRows)\n", dir.c_str()); exit(1);
  }
  fclose(f);
  if (strcmp(kind, "bf16") && strcmp(kind, "f32")) { fprintf(stderr, "%s/meta.txt: pair type %s\n", dir.c_str(), kind); exit(1); }
  d.bf16 = !strcmp(kind, "bf16");
  readRaw(dir + (d.bf16 ? "/x.bf16" : "/x.f32"), d.x, d.rows * d.C * (d.bf16 ? 2 : 4));
  readRaw(dir + "/ln_scale.f32", d.w.lnScale, d.C);
  readRaw(dir + "/ln_offset.f32", d.w.lnOffset, d.C);
  readRaw(dir + "/b1.f32", d.w.b1, d.I);
  readRaw(dir + "/b2.f32", d.w.b2, d.C);
  readRaw(dir + "/w1.f16", d.w.w1, (size_t)d.C * d.I);
  readRaw(dir + "/w2.f16", d.w.w2, (size_t)d.I * d.C);
  return d;
}
