// Inputs, the fp64 reference and the error metrics for the triangle multiplication harness (bench.cu). Everything that
// touches a whole plane runs on the GPU: a 4967-token plane is 24.7 M rows.
#pragma once
#include "trimul.h"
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
// --ref=ln16: the references round the LayerNorm's output to f16, as the kernels do, so that what they measure is the
// projection's arithmetic (its accumulation and the output's rounding) rather than the LayerNorm's f16 rounding
__device__ bool REF_LN16 = false;
__global__ void setRefLn16K(bool on) { REF_LN16 = on; }
__device__ inline double lnAsStored(double v) { return REF_LN16 ? (double)__half2float(__float2half((float)v)) : v; }
constexpr int TRI_C = 128;

// The generated inputs: pair[r][c] = mean[c] + spread[c] * N(0, 1) * xScale, with a few outlier channels times
// outlierScale; the projection ~ N(0, 1 / C) * projScale, its gate and the gating linear ~ N(0, 1 / C) * gateScale;
// LayerNorm scale 1 + 0.3 N(0, 1), offset 0.1 N(0, 1)
struct InputScales {
  float xScale, outlierScale, projScale, gateScale;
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

// The pair. CONSTANT: every row's channels equal (a zero variance)
__global__ void fillPairK(float* x, size_t rows, InputScales s, uint64_t seed, bool constant) {
  const size_t count = rows * TRI_C;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
    const int c = (int)(i % TRI_C);
    const size_t r = i / TRI_C;
    float v;
    if (constant) v = 3.f * normalAt(seed, r * TRI_C);
    else {
      const float mean = 0.5f * normalAt(seed + 1, c), spread = 0.5f + fabsf(normalAt(seed + 2, c));
      v = (mean + spread * normalAt(seed, i)) * s.xScale * (c % OUTLIER_EVERY == 0 ? s.outlierScale : 1.f);
    }
    x[i] = v;
  }
}
// A mask of zeros and ones: about a quarter of the tokens masked out (their rows and columns), and a few single pairs
__global__ void fillMaskK(float* mask, int n, uint64_t seed) {
  const size_t count = (size_t)n * n;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
    const int r = (int)(i / n), c = (int)(i % n);
    const bool off = (mix64(seed + r) & 3) == 0 || (mix64(seed + c) & 3) == 0 || (mix64(seed * 31 + i) & 63) == 0;
    mask[i] = off ? 0.f : 1.f;
  }
}
// NaN, Inf and -Inf in every channel of the masked pairs: none of it may reach a, b or the unmasked rows
__global__ void poisonMaskedK(float* x, const float* mask, size_t rows) {
  const size_t count = rows * TRI_C;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
    if (mask[i / TRI_C] != 0.f) continue;
    x[i] = i % 3 == 0 ? NAN : i % 3 == 1 ? INFINITY : -INFINITY;
  }
}

constexpr float BIAS_SD = 0.1f;   // the generated biases ~ N(0, BIAS_SD^2)
struct HostWeights {
  std::vector<float> lnScale, lnOffset, bias;   // bias [5C] (TriInArgs::bias)
  std::vector<__half> wpg, wg;                  // [C][4C], [C][C]
};
inline HostWeights makeWeights(const InputScales& s, uint64_t seed) {
  constexpr int C = TRI_C;
  HostWeights w;
  w.lnScale.resize(C); w.lnOffset.resize(C); w.wpg.resize((size_t)C * 4 * C); w.wg.resize((size_t)C * C);
  for (int c = 0; c < C; ++c) {
    w.lnScale[c] = 1.f + 0.3f * normalAt(seed, c);
    w.lnOffset[c] = 0.1f * normalAt(seed + 1, c);
  }
  const float sd = 1.f / std::sqrt((float)C);
  for (size_t i = 0; i < w.wpg.size(); ++i)
    w.wpg[i] = __float2half(normalAt(seed + 2, i) * sd * (i % (4 * C) < 2 * C ? s.projScale : s.gateScale));
  for (size_t i = 0; i < w.wg.size(); ++i) w.wg[i] = __float2half(normalAt(seed + 3, i) * sd * s.gateScale);
  w.bias.resize((size_t)5 * C);
  for (size_t i = 0; i < w.bias.size(); ++i) w.bias[i] = BIAS_SD * normalAt(seed + 4, i);
  return w;
}

// The fp64 reference for a list of padded-plane rows q (row q = i * np + j): out[k][0..C) = a, [C..2C) = b, [2C..3C) =
// t2, from the inputs as stored (f32 pair and biases, f16 weights) with no rounding in between. A block a row, a thread
// a channel. Rows outside the square give a = b = 0 and t2 = 0 (t2 is unconstrained there; the comparison skips it).
__global__ void __launch_bounds__(TRI_C) referenceK(const float* pair, const float* mask, int n, int np,
    const float* lnScale, const float* lnOffset, const __half* wpg, const __half* wg, const float* bias,
    const size_t* rows, double* out) {
  constexpr int C = TRI_C;
  __shared__ double xn[C], red[C];
  const int t = threadIdx.x;
  const size_t q = rows[blockIdx.x];
  const int i = (int)(q / np), j = (int)(q % np);
  double* o = out + (size_t)blockIdx.x * 3 * C;
  if (i >= n || j >= n) { o[t] = o[C + t] = o[2 * C + t] = 0; return; }
  const size_t p = (size_t)i * n + j;
  const double m = mask ? mask[p] : 1.0;
  const double v = pair[p * C + t];
  red[t] = v;
  __syncthreads();
  for (int s = C / 2; s; s >>= 1) { if (t < s) red[t] += red[t + s]; __syncthreads(); }
  const double mean = red[0] / C;
  __syncthreads();
  red[t] = (v - mean) * (v - mean);
  __syncthreads();
  for (int s = C / 2; s; s >>= 1) { if (t < s) red[t] += red[t + s]; __syncthreads(); }
  xn[t] = lnAsStored((v - mean) / sqrt(red[0] / C + LN_EPS) * lnScale[t] + lnOffset[t]);
  __syncthreads();
  double pa = bias[2 * t], pb = bias[2 * t + 1], ga = bias[2 * C + 2 * t], gb = bias[2 * C + 2 * t + 1],
         g2 = bias[4 * C + t];
  for (int k = 0; k < C; ++k) {
    const __half* r = wpg + (size_t)k * 4 * C;
    const double x = xn[k];
    pa += x * (double)__half2float(r[2 * t]); pb += x * (double)__half2float(r[2 * t + 1]);
    ga += x * (double)__half2float(r[2 * C + 2 * t]); gb += x * (double)__half2float(r[2 * C + 2 * t + 1]);
    g2 += x * (double)__half2float(wg[(size_t)k * C + t]);
  }
  // (a masked pair is exactly zero, whatever its row holds)
  o[t] = m == 0 ? 0.0 : pa / (1 + exp(-ga)) * m;
  o[C + t] = m == 0 ? 0.0 : pb / (1 + exp(-gb)) * m;
  o[2 * C + t] = g2;
}

// Error sums of one implementation's a, b and t2 (k = 0, 1, 2) against the reference over the listed rows, and of the
// reference rounded to the storage type (the floor no implementation can beat)
struct TensorStats {
  double se, sr, sf, maxAbs, refMaxAbs;
  unsigned long long nonFinite, count, maskedNonZero, big, misround;   // misround: not the reference rounded once
};
struct Outputs {
  const __hip_bfloat16 *a, *b;
  const __half* t2;
};
__device__ inline double storedOf(double v, int k) {
  return k < 2 ? (double)bf16ToFloat(floatToBf16((float)v)) : (double)__half2float(__float2half((float)v));
}
__device__ inline double ulpOf(double v, int k) {   // one unit in the last place of v as stored
  int e;
  frexp(v, &e);
  return ldexp(1.0, e - 1 - (k < 2 ? 7 : 10));
}
__device__ inline double implAt(const Outputs& o, int k, size_t q, int c, size_t cs) {
  if (k == 0) return (double)__bfloat162float(o.a[(size_t)c * cs + q]);
  if (k == 1) return (double)__bfloat162float(o.b[(size_t)c * cs + q]);
  return (double)__half2float(o.t2[q * TRI_C + c]);
}
// pass 0: the sums and maxima; pass 1 (bigBar[k] set): the elements off by more than bigBar[k] and one ulp
__device__ inline void atomicMaxPos(double* p, double v) {   // (non-negative doubles order as their bits)
  atomicMax(reinterpret_cast<unsigned long long*>(p), (unsigned long long)__double_as_longlong(v));
}
__global__ void compareK(Outputs o, const double* ref, const size_t* rows, size_t count, int n, int np, size_t cs,
                         const float* mask, int pass, const double* bigBar, TensorStats* st) {
  TensorStats l[3] = {};
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < count * 3 * TRI_C; e += (size_t)gridDim.x * blockDim.x) {
    const size_t r = e / (3 * TRI_C);
    const int k = (int)(e % (3 * TRI_C)) / TRI_C, c = (int)(e % TRI_C);
    const size_t q = rows[r];
    const int i = (int)(q / np), j = (int)(q % np);
    if (i >= n || j >= n) continue;          // (padding: checked whole by planeK)
    const double y = ref[e], v = implAt(o, k, q, c, cs);
    TensorStats& s = l[k];
    if (pass == 1) {
      s.big += isfinite(v) && fabs(v - y) > fmax(bigBar[k], ulpOf(y, k));
      continue;
    }
    ++s.count;
    s.misround += v != storedOf(y, k);
    if (k < 2 && mask && mask[(size_t)i * n + j] == 0.f && v != 0) ++s.maskedNonZero;
    if (!isfinite(v)) { ++s.nonFinite; continue; }
    const double d = v - y, f = storedOf(y, k) - y;
    s.se += d * d; s.sr += y * y; s.sf += f * f;
    s.maxAbs = fmax(s.maxAbs, fabs(d)); s.refMaxAbs = fmax(s.refMaxAbs, fabs(y));
  }
  for (int k = 0; k < 3; ++k) {
    TensorStats& s = l[k];
    for (int w = warpSize / 2; w; w >>= 1) {
      s.se += __shfl_xor(s.se, w); s.sr += __shfl_xor(s.sr, w); s.sf += __shfl_xor(s.sf, w);
      s.maxAbs = fmax(s.maxAbs, __shfl_xor(s.maxAbs, w)); s.refMaxAbs = fmax(s.refMaxAbs, __shfl_xor(s.refMaxAbs, w));
      s.count += __shfl_xor(s.count, w); s.nonFinite += __shfl_xor(s.nonFinite, w);
      s.maskedNonZero += __shfl_xor(s.maskedNonZero, w); s.big += __shfl_xor(s.big, w); s.misround += __shfl_xor(s.misround, w);
    }
    if ((threadIdx.x & (warpSize - 1)) == 0) {
      TensorStats& g = st[k];
      atomicAdd(&g.se, s.se); atomicAdd(&g.sr, s.sr); atomicAdd(&g.sf, s.sf);
      atomicMaxPos(&g.maxAbs, s.maxAbs); atomicMaxPos(&g.refMaxAbs, s.refMaxAbs);
      atomicAdd(&g.count, s.count); atomicAdd(&g.nonFinite, s.nonFinite);
      atomicAdd(&g.maskedNonZero, s.maskedNonZero); atomicAdd(&g.big, s.big); atomicAdd(&g.misround, s.misround);
    }
  }
}

// Whole-plane comparisons of two implementations' outputs over the real rows (i, j < n): the sums of (x - y)^2 and y^2,
// x's non-finite values, and the elements whose bits differ. Also, of x alone, a and b's padding rows (outside the
// square, through cs) that are not zero.
struct PlaneStats {
  double se[3], sy[3];
  unsigned long long nonFinite[3], bitsDiffer[3], padNonZero;
};
__global__ void planeK(Outputs x, Outputs y, int n, int np, size_t cs, PlaneStats* st) {
  const size_t total = cs * TRI_C;
  double se[3] = {}, sy[3] = {};
  unsigned long long nf[3] = {}, diff[3] = {}, pad = 0;
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < total; e += (size_t)gridDim.x * blockDim.x) {
    // e indexes a and b as [C][cs] and t2 as [cs][C]
    const size_t qab = e % cs, qt = e / TRI_C;
    const bool realAb = qab / np < (size_t)n && qab % np < (size_t)n && qab < (size_t)np * np;
    const bool realT = qt / np < (size_t)n && qt % np < (size_t)n;
    for (int k = 0; k < 3; ++k) {
      uint16_t bx, by;
      if (k == 0) { bx = reinterpret_cast<const uint16_t*>(x.a)[e]; by = reinterpret_cast<const uint16_t*>(y.a)[e]; }
      else if (k == 1) { bx = reinterpret_cast<const uint16_t*>(x.b)[e]; by = reinterpret_cast<const uint16_t*>(y.b)[e]; }
      else { bx = reinterpret_cast<const uint16_t*>(x.t2)[e]; by = reinterpret_cast<const uint16_t*>(y.t2)[e]; }
      const bool real = k < 2 ? realAb : realT;
      if (!real) {
        if (k < 2 && (bx & 0x7fff) != 0) ++pad;
        continue;
      }
      diff[k] += bx != by;
      const double vx = k < 2 ? bf16ToFloat(bx) : (double)__half2float(__ushort_as_half(bx));
      const double vy = k < 2 ? bf16ToFloat(by) : (double)__half2float(__ushort_as_half(by));
      if (!isfinite(vx)) { ++nf[k]; continue; }
      se[k] += (vx - vy) * (vx - vy); sy[k] += vy * vy;
    }
  }
  for (int k = 0; k < 3; ++k) {
    for (int o = warpSize / 2; o; o >>= 1) {
      se[k] += __shfl_xor(se[k], o); sy[k] += __shfl_xor(sy[k], o);
      nf[k] += __shfl_xor(nf[k], o); diff[k] += __shfl_xor(diff[k], o);
    }
  }
  for (int o = warpSize / 2; o; o >>= 1) pad += __shfl_xor(pad, o);
  if ((threadIdx.x & (warpSize - 1)) == 0) {
    for (int k = 0; k < 3; ++k) {
      atomicAdd(&st->se[k], se[k]); atomicAdd(&st->sy[k], sy[k]);
      atomicAdd(&st->nonFinite[k], nf[k]); atomicAdd(&st->bitsDiffer[k], diff[k]);
    }
    atomicAdd(&st->padNonZero, pad);
  }
}

// A dump (af2/src/evoformer.cuh, af2DumpTriIn): meta.txt "n C f32 outgoing|incoming mask|nomask inplace|dst",
// pair.f32 [n*n][C], mask.f32 [n*n] (when "mask"), ln_scale.f32, ln_offset.f32 [C], wpg.f16 [C][4C], wg.f16 [C][C],
// bias.f32 [5C]. The output stage's files beside them are tri_out's.
struct Dump {
  int n = 0, C = 0;
  bool hasMask = false;
  std::string direction;
  std::vector<float> pair, mask;
  HostWeights w;
};
inline std::vector<char> readFile(const std::string& path, bool optional = false) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) {
    if (optional) return {};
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
inline Dump readDump(const std::string& dir) {
  Dump d;
  const std::vector<char> meta = readFile(dir + "/meta.txt");
  char type[16] = {}, dirn[16] = {}, masked[16] = {}, target[16] = {};
  if (sscanf(std::string(meta.begin(), meta.end()).c_str(), "%d %d %15s %15s %15s %15s", &d.n, &d.C, type, dirn,
             masked, target) != 6 ||
      d.n < 1 || d.C != TRI_C || strcmp(type, "f32") || (strcmp(dirn, "outgoing") && strcmp(dirn, "incoming")) ||
      (strcmp(masked, "mask") && strcmp(masked, "nomask")) || (strcmp(target, "inplace") && strcmp(target, "dst"))) {
    fprintf(stderr, "%s/meta.txt: expected \"n 128 f32 outgoing|incoming mask|nomask inplace|dst\"\n", dir.c_str());
    exit(1);
  }
  d.direction = dirn;
  d.hasMask = !strcmp(masked, "mask");
  const size_t rows = (size_t)d.n * d.n;
  d.pair = readAs<float>(dir + "/pair.f32", rows * d.C);
  if (d.hasMask) d.mask = readAs<float>(dir + "/mask.f32", rows);
  d.w.lnScale = readAs<float>(dir + "/ln_scale.f32", d.C);
  d.w.lnOffset = readAs<float>(dir + "/ln_offset.f32", d.C);
  d.w.wpg = readAs<__half>(dir + "/wpg.f16", (size_t)d.C * 4 * d.C);
  d.w.wg = readAs<__half>(dir + "/wg.f16", (size_t)d.C * d.C);
  d.w.bias = readAs<float>(dir + "/bias.f32", (size_t)5 * d.C);
  return d;
}
