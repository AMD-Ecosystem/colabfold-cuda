// Inputs, the fp64 reference and the error metrics for the diffusion attention harness (bench.cu).
#pragma once
#include "diff_attn.h"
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

struct InputScales {
  float q, k, v, gate, bias, qBias;   // standard deviations; bias in log2 units, as stored
};

// counter-based normal deviates (splitmix64, Box-Muller): the same inputs for a seed on any launch geometry
__host__ __device__ inline uint64_t mix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
__host__ __device__ inline float normalAt(uint64_t seed, size_t i) {
  const uint64_t r = mix64(seed ^ mix64(i));
  const float u1 = ((r >> 40) + 1) * (1.f / 16777217.f), u2 = ((r >> 16) & 0xFFFFFF) * (1.f / 16777216.f);
  return sqrtf(-2.f * logf(u1)) * cosf(6.2831853f * u2);
}
__global__ void fillQkvgK(__half* p, size_t count, int W, InputScales s, uint64_t seed) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
    const int role = (int)(i % (4 * (size_t)W)) / W;
    const float sd = role == 0 ? s.q : role == 1 ? s.k : role == 2 ? s.v : s.gate;
    p[i] = __float2half(sd * normalAt(seed, i));
  }
}
// the padding columns j >= n are zero here; the padding check (bench --padtest) poisons them
__global__ void fillBiasK(__half* p, size_t count, int n, int stride, float sd, uint64_t seed) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (int)(i % stride) < n ? __float2half(sd * normalAt(seed, i)) : __float2half(0.f);
}
inline std::vector<float> makeQBias(int W, float sd, uint64_t seed) {
  std::vector<float> b(W);
  for (int e = 0; e < W; ++e) b[e] = sd * normalAt(seed, e);
  return b;
}

// Inputs with a known answer (bench --case=), q bias zero in both:
//   uniform: q = 0 and bias = 0, so every score is 0 and out = sigmoid(g) * mean_j v
//   onekey:  bias -30000 (log2 units) except at key oneKey(i, n), so the softmax is exactly one-hot there and
//            out = sigmoid(g) * v[oneKey]; the scores stay finite, as cf-af3's always are
__host__ __device__ inline int oneKey(int i, int n) { return (int)((7ll * i + 3) % n); }
constexpr float ONE_KEY_OFF = -30000.f;
__global__ void zeroQK(__half* qkvg, size_t positions, int W) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < positions * W; i += (size_t)gridDim.x * blockDim.x)
    qkvg[(i / W) * 4 * W + i % W] = __float2half(0.f);
}
__global__ void fillBiasConstK(__half* p, size_t count, int n, int stride, bool oneKeyOn) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
    const int j = (int)(i % stride), q = (int)((i / stride) % n);
    p[i] = __float2half(j >= n || !oneKeyOn || j == oneKey(q, n) ? 0.f : ONE_KEY_OFF);
  }
}

// One block a (row, head, query): each of its 64 threads keeps an online softmax over its share of the keys in fp64,
// then the first D threads merge them. ref is [rows][n][W].
constexpr int REF_THREADS = 64;
__global__ void __launch_bounds__(REF_THREADS) refDiffAttnK(const __half* qkvg, const __half* bias, int biasStride,
                                                            const float* qBias, int n, int heads, double scale, double* ref) {
  constexpr int D = DIFF_HEAD_DIM;
  const int i = blockIdx.x, h = blockIdx.y, r = blockIdx.z, tid = threadIdx.x, W = heads * D;
  const __half* row = qkvg + (size_t)r * n * 4 * W;
  __shared__ double q[D], sm[REF_THREADS], sl[REF_THREADS], sacc[REF_THREADS][D + 1];
  if (tid < D) {
    const double qb = qBias ? (double)qBias[h * D + tid] : 0.0;
    q[tid] = ((double)__half2float(row[(size_t)i * 4 * W + h * D + tid]) + qb) * scale * M_LOG2E;
  }
  __syncthreads();
  double m = -INFINITY, l = 0, acc[D] = {};
  for (int j = tid; j < n; j += REF_THREADS) {
    const __half* kj = row + (size_t)j * 4 * W + W + h * D;
    double t = (double)__half2float(bias[((size_t)h * n + i) * biasStride + j]);
    for (int e = 0; e < D; ++e) t += q[e] * (double)__half2float(kj[e]);
    const double mNew = fmax(m, t), c0 = exp2(m - mNew), p = exp2(t - mNew);
    l = l * c0 + p;
    for (int e = 0; e < D; ++e) acc[e] = acc[e] * c0 + p * (double)__half2float(kj[W + e]);
    m = mNew;
  }
  sm[tid] = m; sl[tid] = l;
  for (int e = 0; e < D; ++e) sacc[tid][e] = acc[e];
  __syncthreads();
  if (tid >= D) return;
  double M = -INFINITY;
  for (int t = 0; t < REF_THREADS; ++t) M = fmax(M, sm[t]);
  double L = 0, o = 0;
  for (int t = 0; t < REF_THREADS; ++t) {
    if (sm[t] == -INFINITY) continue;     // (a thread with no keys: n < 64)
    const double f = exp2(sm[t] - M);
    L += sl[t] * f; o += sacc[t][tid] * f;
  }
  const double g = (double)__half2float(row[(size_t)i * 4 * W + 3 * W + h * D + tid]);
  ref[((size_t)r * n + i) * W + h * D + tid] = o / L / (1.0 + exp(-g));
}

// the exact answer of the uniform and onekey cases from q/k/v/gate ([rows][n][4W]): [rows][n][W]
inline std::vector<double> knownAnswer(bool oneKeyOn, const std::vector<__half>& x, size_t rows, int n, int heads) {
  const size_t W = (size_t)heads * DIFF_HEAD_DIM;
  std::vector<double> out(rows * n * W), mean(W);
  auto at = [&](size_t r, size_t j, int role, size_t e) { return (double)__half2float(x[((r * n + j) * 4 + role) * W + e]); };
  for (size_t r = 0; r < rows; ++r) {
    std::fill(mean.begin(), mean.end(), 0.0);
    for (int j = 0; j < n; ++j)
      for (size_t e = 0; e < W; ++e) mean[e] += at(r, j, 2, e) / n;
    for (int i = 0; i < n; ++i)
      for (size_t e = 0; e < W; ++e) {
        const double v = oneKeyOn ? at(r, oneKey(i, n), 2, e) : mean[e];
        out[(r * n + i) * W + e] = v / (1.0 + std::exp(-at(r, i, 3, e)));
      }
  }
  return out;
}

struct ErrStats {
  double maxAbs = 0, refMaxAbs = 0, relRms = 0, cosine = 0;
  size_t nonFinite = 0, count = 0;
};
// out (f16) against ref (fp64), both [k][W] for the same k positions
inline ErrStats compareToRef(const std::vector<__half>& out, const std::vector<double>& ref) {
  ErrStats s; s.count = ref.size();
  double se = 0, sr = 0, so = 0, sor = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double o = (double)__half2float(out[i]), r = ref[i];
    if (!std::isfinite(o)) { ++s.nonFinite; continue; }
    const double d = o - r;
    s.maxAbs = std::fmax(s.maxAbs, std::fabs(d)); s.refMaxAbs = std::fmax(s.refMaxAbs, std::fabs(r));
    se += d * d; sr += r * r; so += o * o; sor += o * r;
  }
  s.relRms = std::sqrt(se / sr); s.cosine = sor / std::sqrt(so * sr);
  return s;
}
// the error of the reference itself rounded to f16: the floor of any kernel that stores f16
inline ErrStats f16Floor(const std::vector<double>& ref) {
  std::vector<__half> r16(ref.size());
  for (size_t i = 0; i < ref.size(); ++i) r16[i] = __float2half((float)ref[i]);
  return compareToRef(r16, ref);
}
// a against b over the whole output (both f16)
inline ErrStats compareWhole(const std::vector<__half>& a, const std::vector<__half>& b) {
  std::vector<double> bd(b.size());
  for (size_t i = 0; i < b.size(); ++i) bd[i] = (double)__half2float(b[i]);
  return compareToRef(a, bd);
}

// A dump of one call's inputs from a fold (af3/src/diffusion.cuh, dumpDiffAttnInputs): DIR/meta.txt
// ("n rows heads D biasStride hasQBias"), DIR/qkvg.f16 ([rows][n][4W]), DIR/bias.f16 ([heads][n][biasStride]),
// DIR/qbias.f32 ([W], if hasQBias), raw little-endian
struct Dump {
  int n = 0, heads = 0, D = 0, biasStride = 0, hasQBias = 0;
  size_t rows = 0;
  std::vector<__half> qkvg, bias;
  std::vector<float> qBias;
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
  FILE* f = fopen((dir + "/meta.txt").c_str(), "r");
  if (!f || fscanf(f, "%d %zu %d %d %d %d", &d.n, &d.rows, &d.heads, &d.D, &d.biasStride, &d.hasQBias) != 6) {
    fprintf(stderr, "cannot read %s/meta.txt (n rows heads D biasStride hasQBias)\n", dir.c_str()); exit(1);
  }
  fclose(f);
  if (d.D != DIFF_HEAD_DIM) { fprintf(stderr, "%s: head dim %d, the harness is for %d\n", dir.c_str(), d.D, DIFF_HEAD_DIM); exit(1); }
  const size_t W = (size_t)d.heads * d.D;
  readRaw(dir + "/qkvg.f16", d.qkvg, d.rows * d.n * 4 * W);
  readRaw(dir + "/bias.f16", d.bias, (size_t)d.heads * d.n * d.biasStride);
  if (d.hasQBias) readRaw(dir + "/qbias.f32", d.qBias, W);
  return d;
}
