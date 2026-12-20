// Inputs, the fp64 reference and the error metrics for the AlphaFold 2 triangle multiplication output-stage harness
// (bench.cu). Self-contained: the generic pieces (deviates, bf16 conversions, file reading) are copies of the input-stage
// harness's (../af2_tri_in/reference.cuh), so the two harnesses build independently.
#pragma once
#include "tri_out.h"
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

constexpr double LN_EPS = 1e-5;   // the kernels' LayerNorm (af3/src/fusedtriangle.cuh, lnRowsToShared)
// --ref=ln16: the reference rounds the centre norm's output to f16, as the kernels do, so that what it measures is the
// projection's arithmetic (its accumulation and the output's rounding) rather than the LayerNorm's f16 rounding
__device__ bool REF_LN16 = false;
__global__ void setRefLn16K(bool on) { REF_LN16 = on; }
__device__ inline double lnAsStored(double v) { return REF_LN16 ? (double)__half2float(__float2half((float)v)) : v; }
constexpr int TRI_C = 128;
constexpr float OUT_BIAS_SD = 0.1f;   // the generated output-projection bias, N(0, OUT_BIAS_SD^2)

// The generated inputs' scales: the product's (prodScale), the output projection's (N(0, 1 / C) * projScale) and the
// gate logits' (N(0, 1) * gateScale)
struct InputScales {
  float prodScale, projScale, gateScale;
};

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
__device__ inline void atomicMaxPos(double* p, double v) {   // (non-negative doubles order as their bits)
  atomicMax(reinterpret_cast<unsigned long long*>(p), (unsigned long long)__double_as_longlong(v));
}

// The residual pair, f32: pair[r][c] = mean[c] + spread[c] N(0, 1)
__global__ void fillPairK(float* x, size_t count, uint64_t seed) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
    const int c = (int)(i % TRI_C);
    const float mean = 0.5f * normalAt(seed + 1, c), spread = 0.5f + fabsf(normalAt(seed + 2, c));
    x[i] = mean + spread * normalAt(seed, i);
  }
}

struct OutWeights {
  std::vector<float> cnScale, cnOffset, ob;
  std::vector<__half> wout;   // [C][C]
};
inline OutWeights makeOutWeights(const InputScales& s, uint64_t seed) {
  constexpr int C = TRI_C;
  OutWeights w;
  w.cnScale.resize(C); w.cnOffset.resize(C); w.ob.resize(C); w.wout.resize((size_t)C * C);
  for (int c = 0; c < C; ++c) {
    w.cnScale[c] = 1.f + 0.3f * normalAt(seed, c);
    w.cnOffset[c] = 0.1f * normalAt(seed + 1, c);
    w.ob[c] = OUT_BIAS_SD * normalAt(seed + 3, c);
  }
  const float sd = 1.f / std::sqrt((float)C);
  for (size_t i = 0; i < w.wout.size(); ++i) w.wout[i] = __float2half(normalAt(seed + 2, i) * sd * s.projScale);
  return w;
}
// The product [C][cs] (a contraction's output: per-channel mean and spread, times prodScale) and the gate logits
// [cs][C] (N(0, 1) * gateScale), over the whole padded plane
__global__ void fillProdK(uint16_t* prod, size_t cs, float prodScale, uint64_t seed) {
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < cs * TRI_C; e += (size_t)gridDim.x * blockDim.x) {
    const int c = (int)(e / cs);
    const float mean = normalAt(seed + 1, c), spread = 0.5f + fabsf(normalAt(seed + 2, c));
    prod[e] = floatToBf16((mean + spread * normalAt(seed, e)) * prodScale);
  }
}
__global__ void fillT2K(__half* t2, size_t cs, float gateScale, uint64_t seed) {
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < cs * TRI_C; e += (size_t)gridDim.x * blockDim.x)
    t2[e] = __float2half(normalAt(seed, e) * gateScale);
}
// NaN, Inf and -Inf in the padding rows (outside the n x n square) of the product and the gate
__global__ void poisonPaddingK(uint16_t* prod, __half* t2, int n, int np, size_t cs) {
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < cs * TRI_C; e += (size_t)gridDim.x * blockDim.x) {
    const size_t q = e % cs, qt = e / TRI_C;
    const float v = e % 3 == 0 ? NAN : e % 3 == 1 ? INFINITY : -INFINITY;
    if (q / np >= (size_t)n || q % np >= (size_t)n) prod[e] = floatToBf16(v);
    if (qt / np >= (size_t)n || qt % np >= (size_t)n) t2[e] = __float2half(v);
  }
}

// The fp64 update of each listed pair p (row q = (p / n) np + p % n of the plane): ref[k][c] =
// (LN(prod[q]) Wout + ob)[c] * sigmoid(t2[q][c]). A block a pair.
__global__ void __launch_bounds__(TRI_C) outReferenceK(const uint16_t* prod, const __half* t2, int n, int np, size_t cs,
    const float* cnScale, const float* cnOffset, const __half* wout, const float* ob, const size_t* pairs, double* ref) {
  constexpr int C = TRI_C;
  __shared__ double xn[C], red[C];
  const int t = threadIdx.x;
  const size_t p = pairs[blockIdx.x], q = (p / n) * np + p % n;
  const double v = bf16ToFloat(prod[(size_t)t * cs + q]);
  red[t] = v;
  __syncthreads();
  for (int s = C / 2; s; s >>= 1) { if (t < s) red[t] += red[t + s]; __syncthreads(); }
  const double mean = red[0] / C;
  __syncthreads();
  red[t] = (v - mean) * (v - mean);
  __syncthreads();
  for (int s = C / 2; s; s >>= 1) { if (t < s) red[t] += red[t + s]; __syncthreads(); }
  xn[t] = lnAsStored((v - mean) / sqrt(red[0] / C + LN_EPS) * cnScale[t] + cnOffset[t]);
  __syncthreads();
  double y = ob[t];
  for (int k = 0; k < C; ++k) y += xn[k] * (double)__half2float(wout[(size_t)k * C + t]);
  ref[(size_t)blockIdx.x * C + t] = y / (1 + exp(-(double)__half2float(t2[q * C + t])));
}

// Error sums of the update against the reference over the listed pairs, and of the exact x + update stored in f32 (the
// floor no implementation can beat)
struct TensorStats {
  double se, sr, sf, maxAbs, refMaxAbs;
  unsigned long long nonFinite, count, big, misround;   // misround: not x + the reference rounded once
};
// The update out - x of the listed pairs against the reference, and the storage floor (the exact x + update stored)
__global__ void outCompareK(const float* out, const float* x, const double* ref, const size_t* pairs, size_t count,
                            int pass, double bigBar, TensorStats* st) {
  TensorStats s = {};
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < count * TRI_C; e += (size_t)gridDim.x * blockDim.x) {
    const size_t i = pairs[e / TRI_C] * TRI_C + e % TRI_C;
    const double xv = x[i], ov = out[i], y = ref[e], u = ov - xv;
    const double exact = xv + y, stored = (double)(float)exact;
    int ex;
    frexp(exact, &ex);
    const double ulp = ldexp(1.0, ex - 1 - 23);
    if (pass == 1) {
      s.big += isfinite(ov) && fabs(u - y) > fmax(bigBar, ulp);
      continue;
    }
    ++s.count;
    s.misround += ov != stored;
    if (!isfinite(ov)) { ++s.nonFinite; continue; }
    const double f = stored - exact;
    s.se += (u - y) * (u - y); s.sr += y * y; s.sf += f * f;
    s.maxAbs = fmax(s.maxAbs, fabs(u - y)); s.refMaxAbs = fmax(s.refMaxAbs, fabs(y));
  }
  for (int w = warpSize / 2; w; w >>= 1) {
    s.se += __shfl_xor(s.se, w); s.sr += __shfl_xor(s.sr, w); s.sf += __shfl_xor(s.sf, w);
    s.maxAbs = fmax(s.maxAbs, __shfl_xor(s.maxAbs, w)); s.refMaxAbs = fmax(s.refMaxAbs, __shfl_xor(s.refMaxAbs, w));
    s.count += __shfl_xor(s.count, w); s.nonFinite += __shfl_xor(s.nonFinite, w); s.big += __shfl_xor(s.big, w);
    s.misround += __shfl_xor(s.misround, w);
  }
  if ((threadIdx.x & (warpSize - 1)) == 0) {
    atomicAdd(&st->se, s.se); atomicAdd(&st->sr, s.sr); atomicAdd(&st->sf, s.sf);
    atomicMaxPos(&st->maxAbs, s.maxAbs); atomicMaxPos(&st->refMaxAbs, s.refMaxAbs);
    atomicAdd(&st->count, s.count); atomicAdd(&st->nonFinite, s.nonFinite); atomicAdd(&st->big, s.big);
    atomicAdd(&st->misround, s.misround);
  }
}

// Two outputs a and b as updates of x over [0, count) elements: sum (a - b)^2, sum (b - x)^2, a's non-finite values and
// the elements whose bits differ; over [count, total) the elements of a that are not `untouched` (bits, as stored)
struct PairStats {
  double se, sb;
  unsigned long long nonFinite, bitsDiffer, touched;
};
__global__ void pairStatsK(const float* a, const float* b, const float* x, size_t count, size_t total,
                           const float* untouched, PairStats* st) {
  double se = 0, sb = 0;
  unsigned long long nf = 0, diff = 0, touched = 0;
  const uint32_t* ab = reinterpret_cast<const uint32_t*>(a);
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    if (i >= count) {
      touched += ab[i] != reinterpret_cast<const uint32_t*>(untouched)[i];
      continue;
    }
    diff += ab[i] != reinterpret_cast<const uint32_t*>(b)[i];
    const double va = a[i], vb = b[i], vx = x[i];
    if (!isfinite(va)) { ++nf; continue; }
    se += (va - vb) * (va - vb); sb += (vb - vx) * (vb - vx);
  }
  for (int o = warpSize / 2; o; o >>= 1) {
    se += __shfl_xor(se, o); sb += __shfl_xor(sb, o);
    nf += __shfl_xor(nf, o); diff += __shfl_xor(diff, o); touched += __shfl_xor(touched, o);
  }
  if ((threadIdx.x & (warpSize - 1)) == 0) {
    atomicAdd(&st->se, se); atomicAdd(&st->sb, sb); atomicAdd(&st->nonFinite, nf);
    atomicAdd(&st->bitsDiffer, diff); atomicAdd(&st->touched, touched);
  }
}

inline std::vector<char> readFile(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", path.c_str());
    exit(1);
  }
  std::vector<char> v;
  char buf[1 << 16];
  size_t k;
  while ((k = fread(buf, 1, sizeof buf, f)) > 0) v.insert(v.end(), buf, buf + k);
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

// A dump (af2/src/evoformer.cuh, af2DumpTriIn and af2DumpTriOut), one call's directory: meta.txt
// "n C f32 outgoing|incoming mask|nomask inplace|dst"; pair.f32 [n*n][C]; dst.f32 [n*n][C] when "dst" (the output stage
// adds into it, not into pair); prod.bf16 [C][n*n]; t2.f16 [n*n][C]; cn_scale.f32, cn_offset.f32 [C]; wout.f16 [C][C];
// out_bias.f32 [C]. (The input stage's files beside them are not read here.)
struct OutDump {
  int n = 0, C = 0;
  std::string direction, maskKind, target;
  std::vector<float> pair;    // what the output stage updates: dst.f32 when "dst", else pair.f32
  std::vector<uint16_t> prod;
  std::vector<__half> t2;
  OutWeights w;
};
inline OutDump readOutDump(const std::string& dir) {
  OutDump d;
  const std::vector<char> meta = readFile(dir + "/meta.txt");
  char type[16] = {}, direction[16] = {}, maskKind[16] = {}, target[16] = {};
  if (sscanf(std::string(meta.begin(), meta.end()).c_str(), "%d %d %15s %15s %15s %15s", &d.n, &d.C, type, direction,
             maskKind, target) != 6 || d.n < 1 || d.C != TRI_C || strcmp(type, "f32") ||
      (strcmp(direction, "outgoing") && strcmp(direction, "incoming")) ||
      (strcmp(maskKind, "mask") && strcmp(maskKind, "nomask")) || (strcmp(target, "inplace") && strcmp(target, "dst"))) {
    fprintf(stderr, "%s/meta.txt: expected \"n 128 f32 outgoing|incoming mask|nomask inplace|dst\"\n", dir.c_str());
    exit(1);
  }
  d.direction = direction; d.maskKind = maskKind; d.target = target;
  const size_t rows = (size_t)d.n * d.n;
  d.pair = readAs<float>(dir + (d.target == "dst" ? "/dst.f32" : "/pair.f32"), rows * d.C);
  d.prod = readAs<uint16_t>(dir + "/prod.bf16", rows * d.C);
  d.t2 = readAs<__half>(dir + "/t2.f16", rows * d.C);
  d.w.cnScale = readAs<float>(dir + "/cn_scale.f32", d.C);
  d.w.cnOffset = readAs<float>(dir + "/cn_offset.f32", d.C);
  d.w.wout = readAs<__half>(dir + "/wout.f16", (size_t)d.C * d.C);
  d.w.ob = readAs<float>(dir + "/out_bias.f32", d.C);
  return d;
}
