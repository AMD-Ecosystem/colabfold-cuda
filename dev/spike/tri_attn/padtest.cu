// Bias padding check: the columns n..biasStride-1 of the bias must not reach the output. Runs the candidate with the
// same live inputs and the padding zero, NaN, +Inf, -Inf and 65504, and requires every output finite and bitwise
// identical to the zero-padding run. Sizes with n % 8 != 0: a partial first tile (n below the key tile) and a partial
// tile after full ones.
#include "tri_attn.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define HK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

static uint64_t rngState = 1;
static double uniform01() {
  rngState = rngState * 6364136223846793005ull + 1442695040888963407ull;
  return ((rngState >> 11) + 0.5) / 9007199254740992.0;
}
static double normal(double sd) { return sd * std::sqrt(-2 * std::log(uniform01())) * std::cos(2 * M_PI * uniform01()); }
static uint16_t f16bits(float x) { __half h = __float2half(x); uint16_t b; memcpy(&b, &h, 2); return b; }
static bool finiteF16(uint16_t b) { return (b & 0x7c00) != 0x7c00; }

struct Case { int n; size_t rows; };

int main() {
  const int heads = 4, D = TRI_HEAD_DIM, W = heads * D;
  const Case cases[] = {{2, 2}, {15, 3}, {17, 2}, {33, 3}, {63, 1}, {65, 2}, {68, 3}, {97, 2}, {100, 3}, {129, 2},
                        {1001, 2}, {1207, 2}};
  const struct { const char* name; uint16_t bits; } pads[] = {
    {"nan", 0x7e00}, {"+inf", 0x7c00}, {"-inf", 0xfc00}, {"65504", 0x7bff}};
  int failures = 0;
  for (const Case& c : cases) {
    const int n = c.n, stride = (n + 7) / 8 * 8;
    const size_t qCount = (c.rows * n + TRI_QUERY_PAD) * 4 * (size_t)W, bCount = (size_t)heads * n * stride,
                 oCount = c.rows * n * (size_t)W;
    std::vector<uint16_t> q(qCount), b(bCount, 0);
    for (size_t i = 0; i < qCount; ++i) q[i] = f16bits((float)normal(i % (4 * W) >= 3u * W ? 2.0 : 1.0));
    for (size_t r = 0; r < (size_t)heads * n; ++r)
      for (int j = 0; j < n; ++j) b[r * stride + j] = f16bits((float)normal(2.0));
    __half *dq, *db, *dout;
    HK(hipMalloc(&dq, qCount * 2)); HK(hipMalloc(&db, bCount * 2)); HK(hipMalloc(&dout, oCount * 2));
    HK(hipMemcpy(dq, q.data(), qCount * 2, hipMemcpyHostToDevice));
    auto run = [&](const std::vector<uint16_t>& bias, std::vector<uint16_t>& out) {
      HK(hipMemcpy(db, bias.data(), bCount * 2, hipMemcpyHostToDevice));
      HK(hipMemset(dout, 0xff, oCount * 2));
      TriAttnArgs a{dq, db, stride, dout, n, heads, c.rows, 1.f / std::sqrt((float)D), nullptr};
      triAttnCandidate(a);
      HK(hipGetLastError()); HK(hipDeviceSynchronize());
      out.resize(oCount);
      HK(hipMemcpy(out.data(), dout, oCount * 2, hipMemcpyDeviceToHost));
    };
    std::vector<uint16_t> ref, got;
    run(b, ref);
    size_t refBad = 0;
    for (uint16_t v : ref) refBad += !finiteF16(v);
    printf("n %5d rows %zu stride %5d  zero padding: %zu non-finite of %zu%s\n", n, c.rows, stride, refBad, oCount,
           stride == n ? "  (no padding columns)" : "");
    failures += refBad != 0;
    for (const auto& p : pads) {
      std::vector<uint16_t> bp = b;
      for (size_t r = 0; r < (size_t)heads * n; ++r)
        for (int j = n; j < stride; ++j) bp[r * stride + j] = p.bits;
      run(bp, got);
      size_t bad = 0, diff = 0;
      for (size_t i = 0; i < oCount; ++i) { bad += !finiteF16(got[i]); diff += got[i] != ref[i]; }
      const bool ok = bad == 0 && diff == 0;
      failures += !ok;
      printf("  padding %-6s %s: %zu non-finite, %zu differ from zero padding\n", p.name, ok ? "ok  " : "FAIL", bad, diff);
    }
    HK(hipFree(dq)); HK(hipFree(db)); HK(hipFree(dout));
  }
  printf("PADTEST %s: %d failed (candidate: %s)\n", failures ? "FAIL" : "PASS", failures, triAttnCandidateName());
  return failures ? 1 : 0;
}
