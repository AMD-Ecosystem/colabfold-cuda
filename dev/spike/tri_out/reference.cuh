// Inputs, the fp64 reference and the error metrics for the triangle multiplication output-stage harness (bench.cu). The
// generic pieces (deviates, the pair's fill, bf16 conversions, file reading) are dev/spike/trimul's.
#pragma once
#include "../trimul/reference.cuh"
#include "tri_out.h"

struct OutWeights {
  std::vector<float> cnScale, cnOffset;
  std::vector<__half> wout;   // [C][C]
};
inline OutWeights makeOutWeights(const InputScales& s, uint64_t seed) {
  constexpr int C = TRI_C;
  OutWeights w;
  w.cnScale.resize(C); w.cnOffset.resize(C); w.wout.resize((size_t)C * C);
  for (int c = 0; c < C; ++c) {
    w.cnScale[c] = 1.f + 0.3f * normalAt(seed, c);
    w.cnOffset[c] = 0.1f * normalAt(seed + 1, c);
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

// The fp64 update of each listed pair p (row q = (p / n) np + p % n of the plane): ref[k][c]. A block a pair.
__global__ void __launch_bounds__(TRI_C) outReferenceK(const uint16_t* prod, const __half* t2, int n, int np, size_t cs,
    const float* cnScale, const float* cnOffset, const __half* wout, const size_t* pairs, double* ref) {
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
  double y = 0;
  for (int k = 0; k < C; ++k) y += xn[k] * (double)__half2float(wout[(size_t)k * C + t]);
  ref[(size_t)blockIdx.x * C + t] = y / (1 + exp(-(double)__half2float(t2[q * C + t])));
}

// The update out - x of the listed pairs against the reference, and the storage floor (the exact x + update stored)
__global__ void outCompareK(const void* out, const void* x, bool bf16, const double* ref, const size_t* pairs, size_t count,
                            int pass, double bigBar, TensorStats* st) {
  TensorStats s = {};
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < count * TRI_C; e += (size_t)gridDim.x * blockDim.x) {
    const size_t i = pairs[e / TRI_C] * TRI_C + e % TRI_C;
    const double xv = pairAt(x, bf16, i), ov = pairAt(out, bf16, i), y = ref[e], u = ov - xv;
    const double exact = xv + y, stored = bf16 ? (double)bf16ToFloat(floatToBf16((float)exact)) : (double)(float)exact;
    int ex;
    frexp(exact, &ex);
    const double ulp = ldexp(1.0, ex - 1 - (bf16 ? 7 : 23));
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
// the elements whose bits differ; over [count, total) the elements of a that are not `untouched` (bytes, as stored)
struct PairStats {
  double se, sb;
  unsigned long long nonFinite, bitsDiffer, touched;
};
__global__ void pairStatsK(const void* a, const void* b, const void* x, bool bf16, size_t count, size_t total,
                           const void* untouched, PairStats* st) {
  double se = 0, sb = 0;
  unsigned long long nf = 0, diff = 0, touched = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t ba = bf16 ? reinterpret_cast<const uint16_t*>(a)[i] : reinterpret_cast<const uint32_t*>(a)[i];
    if (i >= count) {
      const uint32_t bu = bf16 ? reinterpret_cast<const uint16_t*>(untouched)[i] : reinterpret_cast<const uint32_t*>(untouched)[i];
      touched += ba != bu;
      continue;
    }
    const uint32_t bb = bf16 ? reinterpret_cast<const uint16_t*>(b)[i] : reinterpret_cast<const uint32_t*>(b)[i];
    diff += ba != bb;
    const double va = pairAt(a, bf16, i), vb = pairAt(b, bf16, i), vx = pairAt(x, bf16, i);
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

// A dump (af3/src/fusedtriangle.cuh, dumpTriIn and dumpTriOut): meta.txt "m C dtype n"; pair.{bf16,f32} [m*m][C];
// prod.bf16 [C][m*m]; t2.f16 [m*m][C]; cn_scale.f32, cn_offset.f32 [C]; wout.f16 [C][C]
struct OutDump {
  int n = 0, C = 0, foldTokens = 0;
  bool bf16 = true;
  std::vector<char> pair;
  std::vector<uint16_t> prod;
  std::vector<__half> t2;
  OutWeights w;
};
inline OutDump readOutDump(const std::string& dir) {
  OutDump d;
  const std::vector<char> meta = readFile(dir + "/meta.txt");
  char type[16] = {};
  if (sscanf(std::string(meta.begin(), meta.end()).c_str(), "%d %d %15s %d", &d.n, &d.C, type, &d.foldTokens) != 4 ||
      d.C != TRI_C || (strcmp(type, "bf16") && strcmp(type, "f32"))) {
    fprintf(stderr, "%s/meta.txt: expected \"m 128 bf16|f32 n\"\n", dir.c_str());
    exit(1);
  }
  d.bf16 = !strcmp(type, "bf16");
  const size_t rows = (size_t)d.n * d.n;
  d.pair = readFile(dir + (d.bf16 ? "/pair.bf16" : "/pair.f32"));
  if (d.pair.size() != rows * d.C * (d.bf16 ? 2 : 4)) { fprintf(stderr, "%s: pair size mismatch\n", dir.c_str()); exit(1); }
  d.prod = readAs<uint16_t>(dir + "/prod.bf16", rows * d.C);
  d.t2 = readAs<__half>(dir + "/t2.f16", rows * d.C);
  d.w.cnScale = readAs<float>(dir + "/cn_scale.f32", d.C);
  d.w.cnOffset = readAs<float>(dir + "/cn_offset.f32", d.C);
  d.w.wout = readAs<__half>(dir + "/wout.f16", (size_t)d.C * d.C);
  return d;
}
