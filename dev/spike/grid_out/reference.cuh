// Inputs, the fp64 reference and the error metrics for the grid attention output-projection harness (bench.cu). The
// update comparison and whole-pair statistics are dev/spike/tri_out's, the generic pieces dev/spike/trimul's.
#pragma once
#include "../tri_out/reference.cuh"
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
// Elements of pairs the call does not update whose bits differ from x
__global__ void outsideTouchedK(const void* out, const void* x, bool bf16, int n, size_t q0, size_t rows, bool tr,
                                unsigned long long* touched) {
  unsigned long long c = 0;
  const size_t count = (size_t)n * n * TRI_C;
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < count; e += (size_t)gridDim.x * blockDim.x) {
    const size_t p = e / TRI_C, a = p / n, b = p % n, Q = tr ? b * n + a : p;
    if (Q >= q0 && Q < q0 + rows) continue;
    const uint32_t bo = bf16 ? reinterpret_cast<const uint16_t*>(out)[e] : reinterpret_cast<const uint32_t*>(out)[e];
    const uint32_t bx = bf16 ? reinterpret_cast<const uint16_t*>(x)[e] : reinterpret_cast<const uint32_t*>(x)[e];
    c += bo != bx;
  }
  for (int o = warpSize / 2; o; o >>= 1) c += __shfl_xor(c, o);
  if ((threadIdx.x & (warpSize - 1)) == 0) atomicAdd(touched, c);
}

// A dump (af3/src/fusedtriangle.cuh, dumpGridOut): meta.txt "m C dtype n tr gridRows callGridRows"; pair.{bf16,f32}
// [m*m][C]; gathered.f16 [gridRows*m][C]; wout.f16 [C][C]; ob.f32 [C] (absent: none)
struct GridOutDump {
  int n = 0, C = 0, foldTokens = 0, gridRows = 0, callGridRows = 0;
  bool bf16 = true, tr = false;
  std::vector<char> pair;
  std::vector<__half> gathered, wout;
  std::vector<float> ob;
};
inline GridOutDump readGridOutDump(const std::string& dir) {
  GridOutDump d;
  const std::vector<char> meta = readFile(dir + "/meta.txt");
  char type[16] = {};
  int tr = 0;
  if (sscanf(std::string(meta.begin(), meta.end()).c_str(), "%d %d %15s %d %d %d %d", &d.n, &d.C, type, &d.foldTokens, &tr,
             &d.gridRows, &d.callGridRows) != 7 || d.C != TRI_C || (strcmp(type, "bf16") && strcmp(type, "f32"))) {
    fprintf(stderr, "%s/meta.txt: expected \"m 128 bf16|f32 n tr gridRows callGridRows\"\n", dir.c_str());
    exit(1);
  }
  d.bf16 = !strcmp(type, "bf16"); d.tr = tr;
  d.pair = readFile(dir + (d.bf16 ? "/pair.bf16" : "/pair.f32"));
  if (d.pair.size() != (size_t)d.n * d.n * d.C * (d.bf16 ? 2 : 4)) { fprintf(stderr, "%s: pair size mismatch\n", dir.c_str()); exit(1); }
  d.gathered = readAs<__half>(dir + "/gathered.f16", (size_t)d.gridRows * d.n * d.C);
  d.wout = readAs<__half>(dir + "/wout.f16", (size_t)d.C * d.C);
  if (!readFile(dir + "/ob.f32", true).empty()) d.ob = readAs<float>(dir + "/ob.f32", d.C);
  return d;
}
