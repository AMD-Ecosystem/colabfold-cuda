// mfmatri::gridInRun declines an attention with a pair mask and leaves its outputs untouched; without the mask the same
// call runs. A masked pair's row holds NaN and Inf here, which the masked attention would otherwise read as k and v.
#include "../../../af3/src/flash.cuh"
#include "../../../af3/src/trimul_mfma.cuh"
#include <cmath>
#include <cstdio>
#include <vector>

#define HK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

int main() {
  constexpr int C = 128, n = 33;
  const size_t pairs = (size_t)n * n;
  std::vector<float> pair(pairs * C), mask(pairs, 1.f), sc(C, 1.f), of(C, 0.f);
  std::vector<__half> wq((size_t)C * 4 * C), wb((size_t)C * 16);
  for (size_t i = 0; i < pair.size(); ++i) pair[i] = std::sin(0.37 * i);
  for (size_t i = 0; i < wq.size(); ++i) wq[i] = __float2half(0.01f * std::cos(0.11 * i));
  for (size_t i = 0; i < wb.size(); ++i) wb[i] = __float2half(0.01f * std::cos(0.13 * i));
  for (int j = 0; j < n; ++j) {            // token 5 masked: its row and column; NaN / Inf in its pairs' rows
    mask[5 * n + j] = mask[j * n + 5] = 0.f;
    for (int c = 0; c < C; ++c) { pair[(5 * n + j) * C + c] = c % 2 ? NAN : INFINITY; pair[(j * n + 5) * C + c] = NAN; }
  }
  float *dPair, *dMask, *dSc, *dOf;
  __half *dWq, *dWb, *dOut, *dBias;
  const size_t outElems = pairs * 4 * C, biasElems = (size_t)4 * n * 40;
  HK(hipMalloc(&dPair, pair.size() * 4)); HK(hipMalloc(&dMask, pairs * 4)); HK(hipMalloc(&dSc, C * 4)); HK(hipMalloc(&dOf, C * 4));
  HK(hipMalloc(&dWq, wq.size() * 2)); HK(hipMalloc(&dWb, wb.size() * 2)); HK(hipMalloc(&dOut, outElems * 2)); HK(hipMalloc(&dBias, biasElems * 2));
  HK(hipMemcpy(dPair, pair.data(), pair.size() * 4, hipMemcpyHostToDevice)); HK(hipMemcpy(dMask, mask.data(), pairs * 4, hipMemcpyHostToDevice));
  HK(hipMemcpy(dSc, sc.data(), C * 4, hipMemcpyHostToDevice)); HK(hipMemcpy(dOf, of.data(), C * 4, hipMemcpyHostToDevice));
  HK(hipMemcpy(dWq, wq.data(), wq.size() * 2, hipMemcpyHostToDevice)); HK(hipMemcpy(dWb, wb.data(), wb.size() * 2, hipMemcpyHostToDevice));
  auto run = [&](const float* m) {
    HK(hipMemset(dOut, 0xff, outElems * 2)); HK(hipMemset(dBias, 0xff, biasElems * 2));   // (0xffff: a NaN no kernel writes)
    const bool ran = mfmatri::gridInRun(dPair, false, m, dSc, dOf, reinterpret_cast<const half*>(dWq), nullptr,
                                        reinterpret_cast<half*>(dOut), n, 0, pairs, false, reinterpret_cast<const half*>(dWb),
                                        reinterpret_cast<half*>(dBias), 4, 40, false, 0, SIZE_MAX);
    HK(hipDeviceSynchronize());
    std::vector<uint16_t> o(outElems);
    HK(hipMemcpy(o.data(), dOut, outElems * 2, hipMemcpyDeviceToHost));
    size_t touched = 0;
    for (uint16_t v : o) touched += v != 0xffff;
    return std::make_pair(ran, touched);
  };
  const auto masked = run(dMask), unmasked = run(nullptr);
  printf("MASKDECLINE masked call: ran %d, outputs written %zu of %zu; unmasked call: ran %d, outputs written %zu\n",
         masked.first, masked.second, outElems, unmasked.first, unmasked.second);
  const bool ok = !masked.first && masked.second == 0 && unmasked.first && unmasked.second == outElems;
  printf("MASKDECLINE %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 2;
}
