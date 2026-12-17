// The pair track's two input kernels on e4m3 MMAs, where the card has the FP8 tensor cores (fp8Tensor): the triangle
// attention's LN + q/k/v/gate (gridInK's form) and the triangle multiplication's LN + a/b/gate projections (triIn256K's
// form, 128 channels, AlphaFold 2's biases). As fp8msa.cuh's transition: the LayerNorm'd pair rows e4m3 at XN_SCALE in
// shared memory, A fragments of m16n8k32 e4m3 MMAs (half the registers of the f16 ones); the weights e4m3 at a
// power-of-two scale and K-contiguous ([n][k]: every fragment a plain ldmatrix over 16-byte pieces, there being no 8-bit
// ldmatrix.trans), staged at half the f16 bytes; f32 accumulators scaled back before the biases. The epilogues are the
// f16 kernels' own: the gate bias, the flash layout (k and v e4m3 for flash8, v transposed into its form), the pair bias
// projection; the gated a/b planes and t2. Measured on a Colab RTX PRO 6000 (dev/af2.md).
//
// 🔴 THE KERNELS ARE COMPILED IN THEIR OWN TRANSLATION UNIT (fp8pair.cu, through fp8pair.h): with them in af2.cu, nvcc
// compiled their NEIGHBOURS differently - transition8K at 146 registers and 10% more instructions where it had 184 and
// fewer, the MSA attention kernels 8-16% slower - and the fold lost what the kernels gained (the RTX PRO 6000's alignment
// fold 606 -> 620 ms with both in, 601 with gridIn8K alone, 634 with triIn8K alone; stubbing their bodies out restored
// every neighbour's code). A device kernel's code depends on the size of the unit it is compiled in. This file is the
// host half: when the form applies, the e4m3 weights, the shared memory.
#pragma once
#include "fp8msa.cuh"
#include "fp8pair.h"
#include "../../af3/src/fused256.cuh"

namespace f8p {
using f8m::F8;
using f8m::XN_SCALE;
// the triangle attention's LN + q/k/v/gate (and pair bias) through gridIn8K: AF2's call (evoformer.cuh) at C 128 and
// 32-wide heads, on an FP8 card; false where it does not apply
inline bool gridIn8(const std::string& key, const float* pair, const float* lnScale, const float* lnOffset, const half* Wq, const float* qb,
                    half* out, int n, size_t q0, size_t rows, bool tr, const half* Wb, half* bias, int heads, int stride, bool swap,
                    uint8_t* kv8, uint8_t* vt8, int C, int NQ, size_t wlo = 0, size_t whi = SIZE_MAX) {
  if (!f8m::on() || LF_FP8_EMULATE || !fp8Mma() || C != 128 || NQ != 512 || (bias && heads > 16)) return false;
  const int warps = rows >= (size_t)128 * 188 ? 8 : 4;
  if (!fitsSmem(gridIn8Smem(warps))) return false;
  const f8m::W& w = f8m::weight(key + "/qkvg", Wq, C, NQ);
  const f8m::W* wb = bias ? &f8m::weight(key + "/feat2d", Wb, C, 16) : nullptr;
  launchGridIn8(PAIR16, warps, pair, lnScale, lnOffset, w.wt, w.inv / XN_SCALE, out, n, q0, rows, tr, wb ? wb->wt : nullptr,
                wb ? wb->inv / XN_SCALE : 0.f, bias, heads, stride, swap, qb, kv8, vt8, wlo, whi, STREAM);
  return true;
}
__global__ void triTiles8K(const half* __restrict__ wt, F8* __restrict__ out, int C, float s) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)5 * C * C) return;
  const int tile = (int)(t / ((size_t)16 * C)), rem = (int)(t % ((size_t)16 * C)), nn = rem / C, k = rem % C;
  out[t] = F8(__half2float(wt[(size_t)tile * C * 16 + (size_t)k * 16 + nn]) * s);
}
inline const f8m::W& triTiles8(const std::string& key, const half* wt, int C) {
  static LF_TLS std::map<std::string, f8m::W> cache;     // (by name: a served process rebuilds the tiles each job)
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  const size_t n = (size_t)5 * C * C;
  unsigned* dm = scratch<unsigned>("f8.absmax", 1);
  CK(cudaMemsetAsync(dm, 0, 4, STREAM));
  f8m::absMaxHalfK<<<256, 256, 0, STREAM>>>(wt, n, dm);
  unsigned hm = 0;
  CK(cudaMemcpyAsync(&hm, dm, 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  float mx; memcpy(&mx, &hm, 4);
  int k = 0;
  if (mx > 0.f) { while (mx * ldexpf(1.f, k + 1) <= fp8Max()) ++k; while (mx * ldexpf(1.f, k) > fp8Max()) --k; }
  f8m::W r; r.inv = ldexpf(1.f, -k);
  F8* o = wpool<F8>(n);
  triTiles8K<<<blocks(n), 256, 0, STREAM>>>(wt, o, C, ldexpf(1.f, k));
  r.wt = o;
  return cache[key] = r;
}
// triIn256K at C 128, 4 warps x 2 row tiles (128 rows a block), biases, e4m3 a and b, half t2, RectMap: its steps - 16 of
// a/b (two tiles a step: the projection's and the gate's 16 columns) then 4 of the gating linear (two of its tiles a step)

// the triangle multiplication's input through triIn8K: AF2's call at C 128 on an FP8 card (a and b e4m3, t2 half); false
// where it does not apply
inline bool triIn8Applies(int C) { return f8m::on() && !LF_FP8_EMULATE && fp8Mma() && C == 128 && fitsSmem(triIn8Smem()); }
// t2: half, or e4m3 (t2e4m3 - half the gate's bytes written here and read by the output kernel, fused256.cuh's T2)
inline bool triIn8(const std::string& key, const float* pair, const float* mask, const float* lnScale, const float* lnOffset,
                   const half* wt, F8* a, F8* b, void* t2, bool t2e4m3, int n, int np, size_t cs, const float* bias, RectMap rm, int C) {
  if (!triIn8Applies(C)) return false;
  const f8m::W& w = triTiles8(key, wt, C);
  Rect r; r.i0 = rm.i0; r.J = rm.J; r.j0 = rm.j0; r.size = rm.size; r.T = rm.T; r.ab0 = rm.ab0; r.ab1 = rm.ab1;
  launchTriIn8(PAIR16, pair, mask, lnScale, lnOffset, w.wt, w.inv / XN_SCALE, a, b, t2, t2e4m3, n, np, cs, bias, r, STREAM);
  return true;
}
// the pair transition x += ReLU(LN(x) W1 + b1) W2 + b2 at C 128 through pairTransition8K on an FP8 card; false where it does
// not apply (W1 [C][I] and W2 [I][C] f16 as AF2 holds them)
// (8 row tiles - 16 warps, 128 rows a block, as the f16 kernel's sm_12x form: on the RTX PRO 6000 at 522 residues 37 ms of
// the 4-pass fold's kernels against 48 at 4 tiles and the f16 kernel's 51)
inline bool transition8(const std::string& key, float* x, size_t rows, int C, int I, const float* lnS, const float* lnO,
                        const half* W1, const half* W2, const float* b1, const float* b2) {
  constexpr int WM = 8;
  if (!f8m::on() || LF_FP8_EMULATE || !fp8Mma() || C != 128 || I % 32 || !fitsSmem(pairTransition8Smem(WM))) return false;
  const f8m::W& w1 = f8m::weight(key + "/w1", W1, C, I);      // [I][C] e4m3: a chunk's 32 rows contiguous
  const f8m::W& w2 = f8m::weight(key + "/w2", W2, I, C);      // [C][I] e4m3: a chunk 32 bytes of each row
  launchPairTransition8(PAIR16, WM, x, lnS, lnO, w1.wt, w2.wt, rows, I, b1, b2, w1.inv / XN_SCALE, w2.inv / f8m::MID_SCALE, STREAM);
  return true;
}
}  // namespace f8p
