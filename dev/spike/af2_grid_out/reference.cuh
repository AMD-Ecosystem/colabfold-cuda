// Inputs, the fp64 reference and the error metrics for cf-af2's grid attention output-projection harness (bench.cu).
// The update comparison, whole-pair statistics and generic pieces are dev/spike/af2_tri_out's.
#pragma once
#include "../af2_tri_out/reference.cuh"
#include "grid_out.h"

// row q of a call -> the index of the pair it updates
__host__ __device__ inline size_t gridOutPair(size_t q0, size_t q, int n, bool tr) {
  const size_t Q = q0 + q;
  return tr ? (Q % n) * n + Q / n : Q;
}
// The attention's output, N(0, 1) * scale, over `rows` rows of the buffer; NaN, Inf and -Inf in rows [rows, total)
__global__ void fillGatheredK(__half* g, size_t rows, size_t total, float scale, uint64_t seed) {
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < total * TRI_C; e += (size_t)gridDim.x * blockDim.x) {
    const float poison = e % 3 == 0 ? NAN : e % 3 == 1 ? INFINITY : -INFINITY;
    g[e] = __float2half(e / TRI_C < rows ? normalAt(seed, e) * scale : poison);
  }
}
// The fp64 update of the listed rows q of the call: ref[k][c]. A block a row.
__global__ void __launch_bounds__(TRI_C) gridOutReferenceK(const __half* gathered, const __half* wout, const float* ob,
                                                           const size_t* rows, double* ref) {
  constexpr int C = TRI_C;
  __shared__ double x[C];
  const int t = threadIdx.x;
  const size_t q = rows[blockIdx.x];
  x[t] = (double)__half2float(gathered[q * C + t]);
  __syncthreads();
  double y = ob ? ob[t] : 0.0;
  for (int k = 0; k < C; ++k) y += x[k] * (double)__half2float(wout[(size_t)k * C + t]);
  ref[(size_t)blockIdx.x * C + t] = y;
}
// Elements of pairs the call does not update whose bits differ from x (f32 pair)
__global__ void outsideTouchedK(const float* out, const float* x, int n, size_t q0, size_t rows, bool tr,
                                unsigned long long* touched) {
  unsigned long long c = 0;
  const size_t count = (size_t)n * n * TRI_C;
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < count; e += (size_t)gridDim.x * blockDim.x) {
    const size_t p = e / TRI_C, a = p / n, b = p % n, Q = tr ? b * n + a : p;
    if (Q >= q0 && Q < q0 + rows) continue;
    c += __float_as_uint(out[e]) != __float_as_uint(x[e]);
  }
  for (int o = warpSize / 2; o; o >>= 1) c += __shfl_xor(c, o);
  if ((threadIdx.x & (warpSize - 1)) == 0) atomicAdd(touched, c);
}

// A dump (af2/src/evoformer.cuh, af2DumpGridIn / af2DumpGridOut), DIR/call<k>/: meta.txt "n C f32 heads Wp stride
// ending|starting inplace|dst"; pair.f32 [n*n][C]; dst.f32 [n*n][C] when "dst" (the projection adds into it, not the
// pair); o.f16 [n*n][Wp]; wout.f16 [Wp][C]; out_bias.f32 [C]; out_meta.txt "gridOut|gemm" (what the fold ran). The
// grid_in files beside them are not read here.
struct GridOutDump {
  int n = 0, C = 0, heads = 0, Wp = 0, stride = 0;
  bool tr = false, dst = false;
  std::string ran;
  std::vector<float> target;   // the pair the projection adds into: dst.f32 when "dst", else pair.f32
  std::vector<__half> gathered, wout;
  std::vector<float> ob;
};
inline GridOutDump readGridOutDump(const std::string& dir) {
  GridOutDump d;
  const std::vector<char> meta = readFile(dir + "/meta.txt");
  char type[16] = {}, dirn[16] = {}, place[16] = {};
  if (sscanf(std::string(meta.begin(), meta.end()).c_str(), "%d %d %15s %d %d %d %15s %15s", &d.n, &d.C, type, &d.heads,
             &d.Wp, &d.stride, dirn, place) != 8 ||
      d.C != TRI_C || strcmp(type, "f32") || (strcmp(dirn, "ending") && strcmp(dirn, "starting")) ||
      (strcmp(place, "inplace") && strcmp(place, "dst"))) {
    fprintf(stderr, "%s/meta.txt: expected \"n 128 f32 heads Wp stride ending|starting inplace|dst\"\n", dir.c_str());
    exit(1);
  }
  if (d.Wp != TRI_C) { fprintf(stderr, "%s: Wp %d, only %d (4 heads of 32) is supported\n", dir.c_str(), d.Wp, TRI_C); exit(1); }
  d.tr = !strcmp(dirn, "ending"); d.dst = !strcmp(place, "dst");
  const size_t pairs = (size_t)d.n * d.n;
  d.target = readAs<float>(dir + (d.dst ? "/dst.f32" : "/pair.f32"), pairs * d.C);
  d.gathered = readAs<__half>(dir + "/o.f16", pairs * d.Wp);
  d.wout = readAs<__half>(dir + "/wout.f16", (size_t)d.Wp * d.C);
  d.ob = readAs<float>(dir + "/out_bias.f32", d.C);
  const std::vector<char> ran = readFile(dir + "/out_meta.txt");
  d.ran = std::string(ran.begin(), ran.end());
  while (!d.ran.empty() && (d.ran.back() == '\n' || d.ran.back() == ' ')) d.ran.pop_back();
  if (d.ran != "gridOut" && d.ran != "gemm") { fprintf(stderr, "%s/out_meta.txt: expected gridOut|gemm\n", dir.c_str()); exit(1); }
  return d;
}
