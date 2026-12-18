// Timing ablation of the baseline, for the matrix-core layer's share of its time. Built with TRI_SPIKE_ABLATE=1
// (lfMfma16816 is one MFMA on the fragments as they are: no gathers, no DPP, no selects) or 2 (also the ldmatrix
// emulation's row-address shuffles removed). The results are WRONG; only the time means anything.
//
//   ablate N ROWS
#include "../../../af3/src/flash.cuh"
#include "reference.cuh"
#include <algorithm>

int main(int argc, char** argv) {
  if (argc != 3) { fprintf(stderr, "ablate N ROWS\n"); return 1; }
  const int n = atoi(argv[1]), heads = 4, W = heads * TRI_HEAD_DIM, stride = (n + 7) / 8 * 8;
  const size_t rows = atol(argv[2]), qCount = (rows * n + TRI_QUERY_PAD) * 4 * W, bCount = (size_t)heads * n * stride;
  __half *qkvg, *bias, *out;
  HK(hipMalloc(&qkvg, qCount * 2)); HK(hipMalloc(&bias, bCount * 2)); HK(hipMalloc(&out, rows * n * W * 2));
  fillQkvgK<<<4096, 256>>>(qkvg, qCount, W, InputScales{1.f, 1.f, 1.f, 2.f, 2.f}, 1);
  fillBiasK<<<4096, 256>>>(bias, bCount, n, stride, 2.f, 2);
  HK(hipGetLastError());
  HK(hipDeviceSynchronize());
  constexpr int WARMUP = 3, ITERS = 20;
  std::vector<float> ms;
  hipEvent_t e0, e1;
  HK(hipEventCreate(&e0)); HK(hipEventCreate(&e1));
  for (int i = 0; i < WARMUP + ITERS; ++i) {
    HK(hipEventRecord(e0, STREAM));
    flashGrid<half>(qkvg, bias, stride, nullptr, out, n, heads, TRI_HEAD_DIM, 0, rows, false, 1.f / sqrtf(32.f));
    HK(hipGetLastError());
    HK(hipEventRecord(e1, STREAM));
    HK(hipEventSynchronize(e1));
    float t; HK(hipEventElapsedTime(&t, e0, e1));
    if (i >= WARMUP) ms.push_back(t);
  }
  std::sort(ms.begin(), ms.end());
  printf("ABLATE level %d n %d rows %zu: median %.3f ms (min %.3f, max %.3f; %d launches)\n", TRI_SPIKE_ABLATE, n, rows,
         ms[ms.size() / 2], ms.front(), ms.back(), ITERS);
  return 0;
}
