// Inputs, the fp64 reference and the error metrics for the cf-af2 grid attention input-projection harness (bench.cu).
// The generic pieces (deviates, the pair's fill, file reading, the error sums' helpers) are the af2_tri_in harness's.
#pragma once
#include "../af2_tri_in/reference.cuh"
#include "grid_in.h"

constexpr int GI_NQ = 4 * TRI_C;     // q, k, v, gate
constexpr int GI_NB = 16;            // the bias projection's (padded) columns
constexpr double GI_LOG2E = 1.4426950408889634;

struct GridWeights {
  std::vector<float> lnScale, lnOffset, qb;   // qb [4C], zero but for the gate's 3C .. 4C; empty: none
  std::vector<__half> wq, wb;                 // [C][4C], [C][16]
};
inline GridWeights makeGridWeights(const InputScales& s, uint64_t seed, int heads, bool withQb) {
  constexpr int C = TRI_C;
  GridWeights w;
  w.lnScale.resize(C); w.lnOffset.resize(C); w.wq.resize((size_t)C * GI_NQ); w.wb.resize((size_t)C * GI_NB);
  for (int c = 0; c < C; ++c) {
    w.lnScale[c] = 1.f + 0.3f * normalAt(seed, c);
    w.lnOffset[c] = 0.1f * normalAt(seed + 1, c);
  }
  const float sd = 1.f / std::sqrt((float)C);
  for (size_t i = 0; i < w.wq.size(); ++i) w.wq[i] = __float2half(normalAt(seed + 2, i) * sd * s.projScale);
  for (size_t i = 0; i < w.wb.size(); ++i)
    w.wb[i] = __float2half((int)(i % GI_NB) < heads ? normalAt(seed + 3, i) * sd * s.gateScale : 0.f);
  if (withQb) {
    w.qb.assign(GI_NQ, 0.f);
    for (int c = 0; c < C; ++c) w.qb[3 * C + c] = 0.5f * normalAt(seed + 4, c);
  }
  return w;
}

// The call's geometry as the kernels see it
struct GridCall {
  int n, heads, stride;
  size_t q0, rows, wlo, wRows;   // wRows: the window's rows
  bool tr, swap, bias;
};
// output row q's pair index, and the bias position (i, jj) of its row
__host__ __device__ inline size_t gridPairOf(const GridCall& g, size_t q) {
  const size_t Q = g.q0 + q, r = Q / g.n, s = Q % g.n;
  return g.tr ? s * g.n + r : Q;
}
__host__ __device__ inline void gridBiasAt(const GridCall& g, size_t q, size_t& i, size_t& jj) {
  const size_t Q = g.q0 + q, r = Q / g.n, s = Q % g.n;
  const bool same = g.swap == g.tr;
  i = same ? r : s; jj = same ? s : r;
}

// The fp64 reference for a list of the call's rows q: ref[k][0 .. 4C) = out (NaN outside the window), [4C .. 4C + 16) =
// the bias columns (0 past heads), from the inputs as stored with no rounding in between. A block a row.
__global__ void __launch_bounds__(TRI_C) gridReferenceK(const float* pair, GridCall g, const float* lnScale,
    const float* lnOffset, const __half* wq, const float* qb, const __half* wb, const size_t* rows, double* out) {
  constexpr int C = TRI_C;
  __shared__ double xn[C], red[C];
  const int t = threadIdx.x;
  const size_t q = rows[blockIdx.x];
  double* o = out + (size_t)blockIdx.x * (GI_NQ + GI_NB);
  const double v = pair[gridPairOf(g, q) * C + t];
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
  const bool inWindow = q >= g.wlo && q - g.wlo < g.wRows;
  for (int c = t; c < GI_NQ; c += C) {
    double s = 0;
    for (int k = 0; k < C; ++k) s += xn[k] * (double)__half2float(wq[(size_t)k * GI_NQ + c]);
    if (qb && c >= 3 * C) s += qb[c];
    o[c] = inWindow ? s : NAN;
  }
  if (t < GI_NB) {
    double s = 0;
    for (int k = 0; k < C; ++k) s += xn[k] * (double)__half2float(wb[(size_t)k * GI_NB + t]);
    o[GI_NQ + t] = GI_LOG2E * s;
  }
}

// Error sums of one implementation's out (k 0) and bias (k 1) against the reference over the listed rows
__device__ inline double gridImplAt(const __half* out, const __half* bias, const GridCall& g, size_t q, int c) {
  if (c < GI_NQ) return (double)__half2float(out[(q - g.wlo) * GI_NQ + c]);
  size_t i, jj;
  gridBiasAt(g, q, i, jj);
  return (double)__half2float(bias[((size_t)(c - GI_NQ) * g.n + i) * g.stride + jj]);
}
// pass 0: the sums and maxima; pass 1: the elements off by more than bigBar[k] and one ulp
__global__ void gridCompareK(const __half* out, const __half* bias, GridCall g, const double* ref, const size_t* rows,
                             size_t count, int pass, const double* bigBar, TensorStats* st) {
  constexpr int W = GI_NQ + GI_NB;
  TensorStats l[2] = {};
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < count * W; e += (size_t)gridDim.x * blockDim.x) {
    const size_t r = e / W, q = rows[r];
    const int c = (int)(e % W), k = c < GI_NQ ? 0 : 1;
    if (k == 0 && !(q >= g.wlo && q - g.wlo < g.wRows)) continue;
    if (k == 1 && (!g.bias || c - GI_NQ >= g.heads)) continue;
    const double y = ref[e], v = gridImplAt(out, bias, g, q, c);
    TensorStats& s = l[k];
    if (pass == 1) {
      s.big += isfinite(v) && fabs(v - y) > fmax(bigBar[k], ulpOf(y, 2));
      continue;
    }
    ++s.count;
    s.misround += v != storedOf(y, 2);
    if (!isfinite(v)) { ++s.nonFinite; continue; }
    const double d = v - y, f = storedOf(y, 2) - y;
    s.se += d * d; s.sr += y * y; s.sf += f * f;
    s.maxAbs = fmax(s.maxAbs, fabs(d)); s.refMaxAbs = fmax(s.refMaxAbs, fabs(y));
  }
  for (int k = 0; k < 2; ++k) {
    TensorStats& s = l[k];
    for (int w = warpSize / 2; w; w >>= 1) {
      s.se += __shfl_xor(s.se, w); s.sr += __shfl_xor(s.sr, w); s.sf += __shfl_xor(s.sf, w);
      s.maxAbs = fmax(s.maxAbs, __shfl_xor(s.maxAbs, w)); s.refMaxAbs = fmax(s.refMaxAbs, __shfl_xor(s.refMaxAbs, w));
      s.count += __shfl_xor(s.count, w); s.nonFinite += __shfl_xor(s.nonFinite, w); s.big += __shfl_xor(s.big, w);
      s.misround += __shfl_xor(s.misround, w);
    }
    if ((threadIdx.x & (warpSize - 1)) == 0) {
      TensorStats& gs = st[k];
      atomicAdd(&gs.se, s.se); atomicAdd(&gs.sr, s.sr); atomicAdd(&gs.sf, s.sf);
      atomicMaxPos(&gs.maxAbs, s.maxAbs); atomicMaxPos(&gs.refMaxAbs, s.refMaxAbs);
      atomicAdd(&gs.count, s.count); atomicAdd(&gs.nonFinite, s.nonFinite); atomicAdd(&gs.big, s.big);
      atomicAdd(&gs.misround, s.misround);
    }
  }
}

// Two f16 buffers element by element: the sums of (x - y)^2 and y^2 over [0, count) where x is finite, x's non-finite
// values there, the elements whose bits differ; and over [count, total) the elements of x that are not `untouched`
struct BufStats {
  double se, sy;
  unsigned long long nonFinite, bitsDiffer, touched;
};
__global__ void bufStatsK(const __half* x, const __half* y, size_t count, size_t total, uint16_t untouched,
                          const unsigned char* valid, BufStats* st) {
  double se = 0, sy = 0;
  unsigned long long nf = 0, diff = 0, touched = 0;
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < total; e += (size_t)gridDim.x * blockDim.x) {
    const uint16_t bx = __half_as_ushort(x[e]), by = __half_as_ushort(y[e]);
    if (e >= count || (valid && !valid[e])) { touched += bx != untouched; continue; }
    diff += bx != by;
    const double vx = __half2float(x[e]), vy = __half2float(y[e]);
    if (!isfinite(vx)) { ++nf; continue; }
    se += (vx - vy) * (vx - vy); sy += vy * vy;
  }
  for (int o = warpSize / 2; o; o >>= 1) {
    se += __shfl_xor(se, o); sy += __shfl_xor(sy, o);
    nf += __shfl_xor(nf, o); diff += __shfl_xor(diff, o); touched += __shfl_xor(touched, o);
  }
  if ((threadIdx.x & (warpSize - 1)) == 0) {
    atomicAdd(&st->se, se); atomicAdd(&st->sy, sy); atomicAdd(&st->nonFinite, nf);
    atomicAdd(&st->bitsDiffer, diff); atomicAdd(&st->touched, touched);
  }
}
// which elements of the bias ([heads][n][stride]) are real (jj < n): the rest is padding that must keep its fill
__global__ void biasValidK(unsigned char* valid, int heads, int n, int stride) {
  const size_t total = (size_t)heads * n * stride;
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < total; e += (size_t)gridDim.x * blockDim.x)
    valid[e] = (int)(e % stride) < n;
}

// A dump (af2/src/evoformer.cuh, af2DumpGridIn): meta.txt "n C f32 heads Wp stride ending|starting inplace|dst",
// pair.f32 [n*n][C], ln_scale.f32, ln_offset.f32 [C], wq.f16 [C][4Wp], qb.f32 [4Wp] (zero but for the gate's), wb.f16
// [C][16]. Wp must be C (cf-af2's four heads of 32); tr is "ending", and cf-af2's call has swap == tr. dst.f32 and the
// output stage's files are not read (the projection reads only the pair).
struct GridDump {
  int n = 0, C = 0, heads = 0, Wp = 0, stride = 0;
  bool tr = false;
  std::vector<float> pair;
  GridWeights w;
};
inline GridDump readGridDump(const std::string& dir) {
  GridDump d;
  const std::vector<char> meta = readFile(dir + "/meta.txt");
  char type[16] = {}, dirn[16] = {}, where[16] = {};
  if (sscanf(std::string(meta.begin(), meta.end()).c_str(), "%d %d %15s %d %d %d %15s %15s", &d.n, &d.C, type, &d.heads,
             &d.Wp, &d.stride, dirn, where) != 8 || d.C != TRI_C || strcmp(type, "f32") ||
      (strcmp(dirn, "ending") && strcmp(dirn, "starting")) || (strcmp(where, "inplace") && strcmp(where, "dst"))) {
    fprintf(stderr, "%s/meta.txt: expected \"n 128 f32 heads Wp stride ending|starting inplace|dst\"\n", dir.c_str());
    exit(1);
  }
  if (d.Wp != d.C) { fprintf(stderr, "%s: Wp %d, only %d (4 heads of 32) is supported\n", dir.c_str(), d.Wp, d.C); exit(1); }
  if (d.heads < 1 || d.heads > GI_NB || d.stride < d.n) {
    fprintf(stderr, "%s: heads %d / stride %d out of range for n %d\n", dir.c_str(), d.heads, d.stride, d.n);
    exit(1);
  }
  d.tr = !strcmp(dirn, "ending");
  const size_t rows = (size_t)d.n * d.n;
  d.pair = readAs<float>(dir + "/pair.f32", rows * d.C);
  d.w.lnScale = readAs<float>(dir + "/ln_scale.f32", d.C);
  d.w.lnOffset = readAs<float>(dir + "/ln_offset.f32", d.C);
  d.w.wq = readAs<__half>(dir + "/wq.f16", (size_t)d.C * GI_NQ);
  d.w.wb = readAs<__half>(dir + "/wb.f16", (size_t)d.C * GI_NB);
  d.w.qb = readAs<float>(dir + "/qb.f32", GI_NQ);
  // the kernels read the gate's bias alone (columns 3C on), as cf-af2 packs it: anything on q, k or v would be lost
  for (int c = 0; c < 3 * d.C; ++c)
    if (d.w.qb[c] != 0.f) { fprintf(stderr, "%s/qb.f32: column %d (q, k or v) is not zero\n", dir.c_str(), c); exit(1); }
  return d;
}
