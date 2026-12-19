// Inputs, the fp64 reference and the error metrics for the 256-channel triangle multiplication output-stage harness
// (bench.cu). The generic pieces (deviates, the pair's fill, file reading) are dev/spike/ef2_tri_in's.
#pragma once
#include "../ef2_tri_in/reference.cuh"
#include "tri_out256.h"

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
// The product [C][cs] (a contraction's output: per-channel mean and spread, times prodScale; CONSTANT: every channel of
// a row equal, a zero variance) and the gate logits [cs][C] (N(0, 1) * gateScale), over the whole padded plane
__global__ void fillProdK(float* prod, size_t cs, float prodScale, uint64_t seed, bool constant) {
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < cs * TRI_C; e += (size_t)gridDim.x * blockDim.x) {
    const int c = (int)(e / cs);
    const size_t q = e % cs;
    if (constant) {
      prod[e] = 3.f * normalAt(seed * 5, q);
      continue;
    }
    const float mean = normalAt(seed + 1, c), spread = 0.5f + fabsf(normalAt(seed + 2, c));
    prod[e] = (mean + spread * normalAt(seed, e)) * prodScale;
  }
}
__global__ void fillT2K(__half* t2, size_t cs, float gateScale, uint64_t seed) {
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < cs * TRI_C; e += (size_t)gridDim.x * blockDim.x)
    t2[e] = __float2half(normalAt(seed, e) * gateScale);
}
// NaN, Inf and -Inf in the padding rows (outside the n x n square) of the product and the gate
__global__ void poisonPaddingK(float* prod, __half* t2, int n, int np, size_t cs) {
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < cs * TRI_C; e += (size_t)gridDim.x * blockDim.x) {
    const size_t q = e % cs, qt = e / TRI_C;
    const float v = e % 3 == 0 ? NAN : e % 3 == 1 ? INFINITY : -INFINITY;
    if (q / np >= (size_t)n || q % np >= (size_t)n) prod[e] = v;
    if (qt / np >= (size_t)n || qt % np >= (size_t)n) t2[e] = __float2half(v);
  }
}

// The fp64 update of each listed pair p (row q = (p / n) np + p % n of the plane): ref[k][c]. A block a pair.
__global__ void __launch_bounds__(TRI_C) outReferenceK(const float* prod, const __half* t2, int n, int np, size_t cs,
    const float* cnScale, const float* cnOffset, const __half* wout, const size_t* pairs, double* ref) {
  constexpr int C = TRI_C;
  __shared__ double xn[C], red[C];
  const int t = threadIdx.x;
  const size_t p = pairs[blockIdx.x], q = (p / n) * np + p % n;
  const double v = prod[(size_t)t * cs + q];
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

// The update out - x of the listed pairs against the reference, and the storage floor (the exact x + update stored in
// f32)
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
// the elements whose bits differ; over [count, total) the elements of a that are not `untouched` (as stored)
struct PairStats {
  double se, sb;
  unsigned long long nonFinite, bitsDiffer, touched;
};
__global__ void pairStatsK(const float* a, const float* b, const float* x, size_t count, size_t total,
                           const float* untouched, PairStats* st) {
  double se = 0, sb = 0;
  unsigned long long nf = 0, diff = 0, touched = 0;
  const uint32_t* ba = reinterpret_cast<const uint32_t*>(a);
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    if (i >= count) {
      touched += ba[i] != reinterpret_cast<const uint32_t*>(untouched)[i];
      continue;
    }
    diff += ba[i] != reinterpret_cast<const uint32_t*>(b)[i];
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

// A dump (ef2/src/trunk.cuh, Tri256Dump): meta.txt "m C f32 L outgoing|incoming"; pair.f32 [m*m][C] (before the
// update); prod.f32 [C][m*m]; t2.f16 [m*m][C]; cn_scale.f32, cn_offset.f32 [C]; wout.f16 [C][C]
struct OutDump {
  DumpMeta meta;
  std::vector<float> pair, prod;
  std::vector<__half> t2;
  OutWeights w;
};
inline OutDump readOutDump(const std::string& dir) {
  OutDump d;
  d.meta = readMeta(dir);
  const int C = d.meta.C;
  const size_t rows = (size_t)d.meta.n * d.meta.n;
  d.pair = readAs<float>(dir + "/pair.f32", rows * C);
  d.prod = readAs<float>(dir + "/prod.f32", rows * C);
  d.t2 = readAs<__half>(dir + "/t2.f16", rows * C);
  d.w.cnScale = readAs<float>(dir + "/cn_scale.f32", C);
  d.w.cnOffset = readAs<float>(dir + "/cn_offset.f32", C);
  d.w.wout = readAs<__half>(dir + "/wout.f16", (size_t)C * C);
  return d;
}
