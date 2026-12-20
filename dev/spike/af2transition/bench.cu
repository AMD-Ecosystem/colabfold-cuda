// AF2 pair transition harness: cf-af2's fused transition (the baseline) and a candidate behind one interface
// (transition.h), checked against an fp64 reference before anything is timed. README.md has the usage.
#define LF_ACC16 1   // as af2/src/af2.cu: the baseline's second product accumulates in f16
#include "../../../af3/src/flash.cuh"
#include "../../../af3/src/pair_tc5.cuh"
#include "../../../af3/src/fusedtransition.cuh"
#include "reference.cuh"
#include "transition.h"
#include <functional>
#include <map>

// The correctness bar (README.md, "Correctness"), on the update y = out - x of the checked rows against fp64:
// relative RMS error and max abs error at most TOL_VS_BASELINE_ERR times the baseline's on the same inputs (the RMS
// also at most TOL_REL_RMS), but never asked to be below TOL_FLOOR_MULT times the storage floor (the error of storing
// the exact out, which on a bf16 pair is most of the update's error); no element off by more than TOL_MAX_REL of max |y| and one unit in the last
// place of out; and the whole output's update against the baseline's within TOL_VS_BASELINE_REL_RMS (or twice the
// floor rule's).
constexpr double TOL_REL_RMS = 1e-2;
constexpr double TOL_MAX_REL = 5e-2;
constexpr double TOL_VS_BASELINE_ERR = 1.0;   // no worse than the baseline
constexpr double TOL_VS_BASELINE_REL_RMS = 2 * TOL_REL_RMS;
constexpr double TOL_FLOOR_MULT = 3;
constexpr double PEAK_F16_TFLOPS = 2500.0;   // MI355X dense FP16 matrix, spec sheet
constexpr int C_PAIR = 128, I_PAIR = 512;    // AF2's pair transition (factor 4)
constexpr size_t GUARD_BYTES = 4096;         // past each output buffer, filled with GUARD_BYTE and checked unchanged
constexpr unsigned char GUARD_BYTE = 0xA5;

using Impl = std::function<void(const TransitionArgs&)>;

// cf-af2's call (evoformer.cuh: transition at 128 channels -> fusedTransitionRaw<true> on HIP; the FP8 and small-pair
// forms are never taken there), the pair's storage type set as the Evoformer sets it
static void runBaseline(const TransitionArgs& a) {
  PAIR16 = a.pairBf16;
  if (!fusedTransitionRaw<true>(a.x, a.rows, a.C, a.I, a.lnScale, a.lnOffset, reinterpret_cast<const half*>(a.w1),
                                reinterpret_cast<const half*>(a.w2), a.b1, a.b2)) {
    fprintf(stderr, "fusedTransitionRaw refused rows %zu C %d I %d\n", a.rows, a.C, a.I);
    exit(1);
  }
}
static const std::map<std::string, std::pair<Impl, const char*>>& impls() {
  static const std::map<std::string, std::pair<Impl, const char*>> m = {
    {"baseline", {runBaseline, "fusedTransitionRaw<true> (cf-af2 on HIP)"}},
    {"candidate", {transitionCandidate, transitionCandidateName()}},
  };
  return m;
}

struct Options {
  long rows = -1;              // -1: n * n
  int n = 1208, warmup = 3, iters = 10, repeats = 3, checkRows = 2048;
  std::string impl = "baseline", inputs, scales = "typical", inputCase = "random", pair;   // pair: "" is bf16, or a dump's own type
  uint64_t seed = 1;
  bool time = true, sweep = false, noBaseline = false;
};
static void usage() {
  fprintf(stderr,
          "bench [--n=N | --rows=R] [--impl=baseline|candidate] [--pair=bf16|f32] [--scales=typical|wide]\n"
          "      [--case=random|constant|zerow2|nanrows] [--inputs=DUMP_DIR] [--seed=S] [--check-rows=K] [--warmup=W]\n"
          "      [--iters=I] [--repeats=P] [--no-time] [--no-baseline]\n"
          "bench --sweep [--impl=...]     correctness only, over awkward row counts and every input case\n");
  exit(1);
}
static Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const char* s = argv[i];
    auto val = [&](const char* key) -> const char* {
      const size_t k = strlen(key);
      return strncmp(s, key, k) == 0 && s[k] == '=' ? s + k + 1 : nullptr;
    };
    if (const char* v = val("--n")) o.n = atoi(v);
    else if (const char* v = val("--rows")) o.rows = atol(v);
    else if (const char* v = val("--impl")) o.impl = v;
    else if (const char* v = val("--pair")) o.pair = v;
    else if (const char* v = val("--scales")) o.scales = v;
    else if (const char* v = val("--case")) o.inputCase = v;
    else if (const char* v = val("--inputs")) o.inputs = v;
    else if (const char* v = val("--seed")) o.seed = strtoull(v, nullptr, 10);
    else if (const char* v = val("--check-rows")) o.checkRows = atoi(v);
    else if (const char* v = val("--warmup")) o.warmup = atoi(v);
    else if (const char* v = val("--iters")) o.iters = atoi(v);
    else if (const char* v = val("--repeats")) o.repeats = atoi(v);
    else if (!strcmp(s, "--no-time")) o.time = false;
    else if (!strcmp(s, "--no-baseline")) o.noBaseline = true;
    else if (!strcmp(s, "--sweep")) o.sweep = true;
    else { fprintf(stderr, "unknown argument %s\n", s); usage(); }
  }
  if (!impls().count(o.impl)) { fprintf(stderr, "unknown --impl=%s\n", o.impl.c_str()); usage(); }
  if (o.scales != "typical" && o.scales != "wide") { fprintf(stderr, "unknown --scales=%s\n", o.scales.c_str()); usage(); }
  if (!o.pair.empty() && o.pair != "bf16" && o.pair != "f32") { fprintf(stderr, "unknown --pair=%s\n", o.pair.c_str()); usage(); }
  if (o.inputCase != "random" && o.inputCase != "constant" && o.inputCase != "zerow2" && o.inputCase != "nanrows") {
    fprintf(stderr, "unknown --case=%s\n", o.inputCase.c_str()); usage();
  }
  if (!o.inputs.empty() && o.inputCase != "random") { fprintf(stderr, "--case applies to generated inputs only\n"); usage(); }
  // (the fused kernel needs more than 64 KiB of LDS below 6785 rows, so it refuses on an MI300X or MI200)
  if (o.noBaseline && o.time) { fprintf(stderr, "--no-baseline checks only: add --no-time\n"); usage(); }
  return o;
}
static InputScales scalesFor(const std::string& name) {
  // typical: LayerNorm'd rows of about unit size into W1 of unit gain; wide: pre-activations of standard deviation
  // about 3 (the SiLU's saturated ends), and input channels 20 times the others
  if (name == "wide") return {4.f, 20.f, 3.f, 2.f, 1.f, 0.5f};
  return {1.f, 1.f, 1.f, 1.f, 0.2f, 0.1f};
}

struct Problem {
  TransitionArgs args{};
  // the output buffers have GUARD_BYTES past their rows; outPoison is the nanrows case's run on poisoned rows
  void *xIn = nullptr, *outBase = nullptr, *outImpl = nullptr, *outImpl2 = nullptr, *outPoison = nullptr;
  size_t bytes = 0;
  HostWeights w;
};
// Weight buffers are never freed: transitionW1Tiles (and a candidate's packing) caches by the weight's
// address, so a later problem's weights must never reuse a freed one's.
static void uploadWeights(Problem& p) {
  auto upload = [](const auto& v) {
    void* d;
    const size_t bytes = v.size() * sizeof(v[0]);
    HK(hipMalloc(&d, bytes));
    HK(hipMemcpy(d, v.data(), bytes, hipMemcpyHostToDevice));
    return d;
  };
  p.args.lnScale = static_cast<const float*>(upload(p.w.lnScale));
  p.args.lnOffset = static_cast<const float*>(upload(p.w.lnOffset));
  p.args.b1 = static_cast<const float*>(upload(p.w.b1));
  p.args.b2 = static_cast<const float*>(upload(p.w.b2));
  p.args.w1 = static_cast<const __half*>(upload(p.w.w1));
  p.args.w2 = static_cast<const __half*>(upload(p.w.w2));
}
// the nanrows case's poisoned rows: NaN in one channel, +Inf in one, or -Inf in every channel
__host__ __device__ inline int poisonKind(size_t row) {
  const size_t m = row % 97;
  return m == 5 ? 1 : m == 50 ? 2 : m == 80 ? 3 : 0;
}
__global__ void poisonRowsK(void* x, bool bf16, size_t rows, int C) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < rows * C; i += (size_t)gridDim.x * blockDim.x) {
    const size_t r = i / C;
    const int c = (int)(i % C), k = poisonKind(r);
    float v;
    if (k == 1 && c == (int)(r % C)) v = NAN;
    else if (k == 2 && c == 0) v = INFINITY;
    else if (k == 3) v = -INFINITY;
    else continue;
    if (bf16) reinterpret_cast<uint16_t*>(x)[i] = floatToBf16(v);
    else reinterpret_cast<float*>(x)[i] = v;
  }
}
static Problem makeProblem(const Options& o) {
  Problem p;
  Dump dump;
  bool bf16 = o.pair != "f32";
  int C = C_PAIR, I = I_PAIR;
  if (!o.inputs.empty()) {
    dump = readDump(o.inputs); C = dump.C; I = dump.I;
    if (o.pair.empty()) bf16 = dump.bf16;
    if (bf16 && !dump.bf16) { fprintf(stderr, "--pair=bf16 would round an f32 dump\n"); exit(1); }
  }
  const size_t rows = o.rows > 0 ? (size_t)o.rows : !o.inputs.empty() ? dump.rows : (size_t)o.n * o.n;
  if (!o.inputs.empty() && rows > dump.rows) { fprintf(stderr, "the dump has %zu rows, %zu asked\n", dump.rows, rows); exit(1); }
  p.bytes = rows * C * (bf16 ? 2 : 4);
  HK(hipMalloc(&p.xIn, p.bytes));
  for (void** b : {&p.outBase, &p.outImpl, &p.outImpl2, &p.outPoison}) {
    HK(hipMalloc(b, p.bytes + GUARD_BYTES));
    HK(hipMemset(static_cast<char*>(*b) + p.bytes, GUARD_BYTE, GUARD_BYTES));
  }
  const InputScales s = scalesFor(o.scales);
  if (!o.inputs.empty()) {
    if (bf16 == dump.bf16) {
      HK(hipMemcpy(p.xIn, dump.x.data(), p.bytes, hipMemcpyHostToDevice));
    } else {   // a bf16 dump stored as f32 (exactly): the update's error is then the arithmetic's, not the storage's
      std::vector<float> wide(rows * C);
      for (size_t i = 0; i < wide.size(); ++i) {
        uint16_t b;
        memcpy(&b, dump.x.data() + 2 * i, 2);
        wide[i] = bf16ToFloat(b);
      }
      HK(hipMemcpy(p.xIn, wide.data(), p.bytes, hipMemcpyHostToDevice));
    }
    p.w = dump.w;
  } else {
    fillXK<<<4096, 256>>>(p.xIn, bf16, rows, C, s, o.seed, o.inputCase == "constant");
    HK(hipGetLastError());
    p.w = makeWeights(C, I, s, o.seed * 7919 + 1, o.inputCase == "zerow2");
  }
  uploadWeights(p);
  HK(hipDeviceSynchronize());
  p.args.pairBf16 = bf16; p.args.rows = rows; p.args.C = C; p.args.I = I; p.args.stream = STREAM;
  return p;
}
static void freeProblem(Problem& p) {
  for (void* b : {p.xIn, p.outBase, p.outImpl, p.outImpl2, p.outPoison}) HK(hipFree(b));
  p = Problem{};
}
// out = a copy of x (its rows poisoned if asked), then the implementation on it
static void launch(const Impl& f, const Problem& p, void* out, bool poison = false) {
  HK(hipMemcpyAsync(out, p.xIn, p.bytes, hipMemcpyDeviceToDevice, STREAM));
  if (poison) {
    poisonRowsK<<<4096, 256, 0, STREAM>>>(out, p.args.pairBf16, p.args.rows, p.args.C);
    HK(hipGetLastError());
  }
  TransitionArgs a = p.args;
  a.x = static_cast<float*>(out);
  f(a);
  HK(hipGetLastError());
}
// whether the GUARD_BYTES past out's rows are still GUARD_BYTE
static bool guardIntact(const Problem& p, const void* out) {
  std::vector<unsigned char> g(GUARD_BYTES);
  HK(hipMemcpy(g.data(), static_cast<const char*>(out) + p.bytes, GUARD_BYTES, hipMemcpyDeviceToHost));
  return std::all_of(g.begin(), g.end(), [](unsigned char b) { return b == GUARD_BYTE; });
}
// The nanrows case: over the rows not poisoned, elements whose bits differ between the run on poisoned rows and the
// clean run, and non-finite outputs
struct PoisonStats {
  unsigned long long cleanDiffer, cleanNonFinite;
};
__global__ void poisonStatsK(const void* poisoned, const void* clean, bool bf16, size_t rows, int C, PoisonStats* out) {
  unsigned long long differ = 0, nf = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < rows * C; i += (size_t)gridDim.x * blockDim.x) {
    if (poisonKind(i / C)) continue;
    const uint32_t a = bf16 ? reinterpret_cast<const uint16_t*>(poisoned)[i] : reinterpret_cast<const uint32_t*>(poisoned)[i];
    const uint32_t b = bf16 ? reinterpret_cast<const uint16_t*>(clean)[i] : reinterpret_cast<const uint32_t*>(clean)[i];
    const float v = bf16 ? bf16ToFloat((uint16_t)a) : __uint_as_float(a);
    differ += a != b;
    nf += !isfinite(v);
  }
  if (differ) atomicAdd(&out->cleanDiffer, differ);
  if (nf) atomicAdd(&out->cleanNonFinite, nf);
}
static PoisonStats poisonStats(const Problem& p, const void* poisoned, const void* clean) {
  PoisonStats* d;
  HK(hipMalloc(&d, sizeof(PoisonStats)));
  HK(hipMemset(d, 0, sizeof(PoisonStats)));
  poisonStatsK<<<4096, 256>>>(poisoned, clean, p.args.pairBf16, p.args.rows, p.args.C, d);
  HK(hipGetLastError());
  PoisonStats h;
  HK(hipMemcpy(&h, d, sizeof(h), hipMemcpyDeviceToHost));
  HK(hipFree(d));
  return h;
}

// Whole-output statistics on the device: a against b as updates of x (sum (a - b)^2 and sum (b - x)^2), a's non-finite
// values, max |a - b|, and the elements whose bits differ
struct WholeStats {
  double se, sb, maxAbs;
  unsigned long long nonFinite, bitsDiffer;
};
__device__ inline float elemAt(const void* p, bool bf16, size_t i) {
  return bf16 ? bf16ToFloat(reinterpret_cast<const uint16_t*>(p)[i]) : reinterpret_cast<const float*>(p)[i];
}
__device__ inline uint32_t bitsAt(const void* p, bool bf16, size_t i) {
  return bf16 ? reinterpret_cast<const uint16_t*>(p)[i] : reinterpret_cast<const uint32_t*>(p)[i];
}
__global__ void wholeStatsK(const void* a, const void* b, const void* x, bool bf16, size_t count, WholeStats* out) {
  double se = 0, sb = 0, mx = 0;
  unsigned long long nf = 0, diff = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
    const float va = elemAt(a, bf16, i), vb = elemAt(b, bf16, i), vx = elemAt(x, bf16, i);
    diff += bitsAt(a, bf16, i) != bitsAt(b, bf16, i);
    if (!isfinite(va)) { ++nf; continue; }
    const double d = (double)va - vb, ub = (double)vb - vx;
    se += d * d; sb += ub * ub; mx = fmax(mx, fabs(d));
  }
  for (int o = warpSize / 2; o; o >>= 1) {
    se += __shfl_xor(se, o); sb += __shfl_xor(sb, o); mx = fmax(mx, __shfl_xor(mx, o));
    nf += __shfl_xor(nf, o); diff += __shfl_xor(diff, o);
  }
  if ((threadIdx.x & (warpSize - 1)) == 0) {
    atomicAdd(&out->se, se); atomicAdd(&out->sb, sb); atomicAdd(&out->nonFinite, nf); atomicAdd(&out->bitsDiffer, diff);
    // (a max of non-negative doubles through their bits, which order as unsigned integers)
    atomicMax(reinterpret_cast<unsigned long long*>(&out->maxAbs), (unsigned long long)__double_as_longlong(mx));
  }
}
static WholeStats wholeStats(const void* a, const void* b, const Problem& p) {
  WholeStats* d;
  HK(hipMalloc(&d, sizeof(WholeStats)));
  HK(hipMemset(d, 0, sizeof(WholeStats)));
  wholeStatsK<<<4096, 256>>>(a, b, p.xIn, p.args.pairBf16, p.args.rows * p.args.C, d);
  HK(hipGetLastError());
  WholeStats h;
  HK(hipMemcpy(&h, d, sizeof(h), hipMemcpyDeviceToHost));
  HK(hipFree(d));
  return h;
}

static std::vector<size_t> checkedRows(size_t rows, int k) {
  std::vector<size_t> r;
  if (rows <= (size_t)k) {
    for (size_t i = 0; i < rows; ++i) r.push_back(i);
    return r;
  }
  r = {0, 1, rows - 2, rows - 1};
  for (int i = 1; i + 1 < k - 3; ++i) r.push_back(rows * i / (k - 4) + i % 7);   // (offsets off any tile's grid)
  for (size_t& v : r) v = std::min(v, rows - 1);
  std::sort(r.begin(), r.end());
  r.erase(std::unique(r.begin(), r.end()), r.end());
  return r;
}
// rows of a device [rows][C] buffer as doubles
static std::vector<double> fetchRows(const void* d, const Problem& p, const std::vector<size_t>& rows) {
  const int C = p.args.C;
  const size_t es = p.args.pairBf16 ? 2 : 4;
  std::vector<char> raw(rows.size() * C * es);
  for (size_t k = 0; k < rows.size(); ++k)
    HK(hipMemcpy(raw.data() + k * C * es, static_cast<const char*>(d) + rows[k] * C * es, C * es, hipMemcpyDeviceToHost));
  std::vector<double> v(rows.size() * C);
  for (size_t i = 0; i < v.size(); ++i) {
    if (p.args.pairBf16) { uint16_t b; memcpy(&b, raw.data() + 2 * i, 2); v[i] = bf16ToFloat(b); }
    else { float f; memcpy(&f, raw.data() + 4 * i, 4); v[i] = f; }
  }
  return v;
}
static double roundStored(double v, bool bf16) { return bf16 ? bf16ToFloat(floatToBf16((float)v)) : (double)(float)v; }

struct CheckResult {
  std::vector<size_t> rows;
  ErrStats floor, baseRef, vsRef, outFloor, outBase, outRef;
  WholeStats vsBase{}, repeat{};
  double relBar = 0, maxAbsBar = 0, vsBaseBar = 0, vsBaseRelRms = 0;
  size_t bigErrors = 0;   // elements of y off by more than TOL_MAX_REL of max |y| and one unit in the last place of out
  bool deterministic = false, zeroW2Exact = true, guardOk = false, ok = false;
  PoisonStats poison{}, basePoison{};   // the nanrows case
  bool poisonOk = true;
};
// one unit in the last place of v as stored
static double ulpStored(double v, bool bf16) {
  int e;
  std::frexp(v, &e);   // |v| in [2^(e-1), 2^e)
  return std::ldexp(1.0, e - 1 - (bf16 ? 7 : 23));
}
static CheckResult check(const Options& o, Problem& p, const Impl& impl) {
  CheckResult c;
  // (--no-baseline: the implementation stands in for the baseline, so only the fixed bar and the fp64 numbers bind)
  launch(o.noBaseline ? impl : impls().at("baseline").first, p, p.outBase);
  launch(impl, p, p.outImpl);
  launch(impl, p, p.outImpl2);
  HK(hipDeviceSynchronize());
  c.guardOk = guardIntact(p, p.outBase) && guardIntact(p, p.outImpl) && guardIntact(p, p.outImpl2);
  if (o.inputCase == "nanrows") {
    // (the baseline's poisoned run first, compared and kept nowhere: outPoison is then reused for the implementation)
    if (!o.noBaseline) {
      launch(impls().at("baseline").first, p, p.outPoison, true);
      HK(hipDeviceSynchronize());
      c.basePoison = poisonStats(p, p.outPoison, p.outBase);
    }
    launch(impl, p, p.outPoison, true);
    HK(hipDeviceSynchronize());
    c.poison = poisonStats(p, p.outPoison, p.outImpl);
    c.poisonOk = c.poison.cleanDiffer == 0 && c.poison.cleanNonFinite == 0 && guardIntact(p, p.outPoison);
  }
  c.repeat = wholeStats(p.outImpl2, p.outImpl, p);
  c.deterministic = c.repeat.bitsDiffer == 0;
  c.vsBase = wholeStats(p.outImpl, p.outBase, p);
  c.vsBaseRelRms = c.vsBase.sb > 0 ? std::sqrt(c.vsBase.se / c.vsBase.sb) : (c.vsBase.se > 0 ? INFINITY : 0);
  c.rows = checkedRows(p.args.rows, o.checkRows);
  const int C = p.args.C;
  const std::vector<double> x = fetchRows(p.xIn, p, c.rows), base = fetchRows(p.outBase, p, c.rows),
                            mine = fetchRows(p.outImpl, p, c.rows);
  std::vector<double> y(x.size()), yFloor(x.size()), yBase(x.size()), yMine(x.size()), out(x.size()), outFloor(x.size());
  for (size_t k = 0; k < c.rows.size(); ++k) referenceRow(&x[k * C], C, p.args.I, p.w, &y[k * C]);
  for (size_t i = 0; i < x.size(); ++i) {
    out[i] = x[i] + y[i];
    outFloor[i] = roundStored(out[i], p.args.pairBf16);
    yFloor[i] = outFloor[i] - x[i];
    yBase[i] = base[i] - x[i];
    yMine[i] = mine[i] - x[i];
    if (o.inputCase == "zerow2" && (mine[i] != x[i] || base[i] != x[i])) c.zeroW2Exact = false;
  }
  c.floor = compareToRef(yFloor, y);
  c.baseRef = compareToRef(yBase, y);
  c.vsRef = compareToRef(yMine, y);
  c.outFloor = compareToRef(outFloor, out);
  c.outBase = compareToRef(base, out);
  c.outRef = compareToRef(mine, out);
  c.relBar = std::max(std::min(TOL_REL_RMS, TOL_VS_BASELINE_ERR * c.baseRef.relRms), TOL_FLOOR_MULT * c.floor.relRms);
  c.maxAbsBar = std::max(TOL_VS_BASELINE_ERR * c.baseRef.maxAbs, TOL_FLOOR_MULT * c.floor.maxAbs);
  c.vsBaseBar = std::max(TOL_VS_BASELINE_REL_RMS, 2 * TOL_FLOOR_MULT * c.floor.relRms);
  for (size_t i = 0; i < x.size(); ++i)
    c.bigErrors += std::fabs(yMine[i] - y[i]) > std::max(TOL_MAX_REL * c.vsRef.refMaxAbs, ulpStored(out[i], p.args.pairBf16));
  const bool zeroUpdate = o.inputCase == "zerow2";
  c.ok = c.vsRef.nonFinite == 0 && c.vsBase.nonFinite == 0 && c.deterministic && c.zeroW2Exact && c.guardOk && c.poisonOk &&
         (zeroUpdate || (c.vsRef.relRms <= c.relBar && c.vsRef.maxAbs <= c.maxAbsBar && c.bigErrors == 0 && c.vsBaseRelRms <= c.vsBaseBar));
  return c;
}
static void printErr(const char* what, const ErrStats& s) {
  printf("  %-30s relRMS %.3e  maxAbs %.3e  maxAbs/max|ref| %.3e  cosine %.9f  non-finite %zu of %zu\n", what, s.relRms,
         s.maxAbs, s.refMaxAbs > 0 ? s.maxAbs / s.refMaxAbs : 0.0, s.cosine, s.nonFinite, s.count);
}
static void printCheck(const Options& o, const Problem& p, const CheckResult& c) {
  printf("correctness: %zu checked rows of %zu (first, last, spread); pair %s; inputs %s\n", c.rows.size(), p.args.rows,
         p.args.pairBf16 ? "bf16" : "f32", o.inputs.empty() ? (o.inputCase + " " + o.scales).c_str() : o.inputs.c_str());
  if (o.noBaseline) printf("  (--no-baseline: the \"baseline\" lines below are the implementation itself)\n");
  printf(" the update y = out - x against fp64:\n");
  printErr("storage floor", c.floor);
  printErr("baseline vs fp64", c.baseRef);
  printErr((o.impl + " vs fp64").c_str(), c.vsRef);
  printf(" the output out = x + y against fp64:\n");
  printErr("storage floor", c.outFloor);
  printErr("baseline vs fp64", c.outBase);
  printErr((o.impl + " vs fp64").c_str(), c.outRef);
  printf("  %s vs baseline, all rows: update relRMS %.3e, maxAbs %.3e, %llu of %zu elements differ, non-finite %llu\n",
         o.impl.c_str(), c.vsBaseRelRms, c.vsBase.maxAbs, c.vsBase.bitsDiffer, p.args.rows * p.args.C, c.vsBase.nonFinite);
  printf("  %s repeat run identical: %s\n", o.impl.c_str(), c.deterministic ? "yes" : "NO");
  if (o.inputCase == "zerow2") printf("  W2 = 0, output identical to the input: %s\n", c.zeroW2Exact ? "yes" : "NO");
  printf("  the %zu bytes past every output unchanged: %s\n", GUARD_BYTES, c.guardOk ? "yes" : "NO");
  if (o.inputCase == "nanrows")
    printf("  NaN/Inf rows (row %% 97 in 5, 50, 80): over the other rows, %s %llu elements differ from the clean run, %llu "
           "non-finite (baseline: %llu, %llu)\n", o.impl.c_str(), c.poison.cleanDiffer, c.poison.cleanNonFinite,
           c.basePoison.cleanDiffer, c.basePoison.cleanNonFinite);
  printf("  elements off by more than %.0e of max|y| and 1 ulp of out: %zu\n", TOL_MAX_REL, c.bigErrors);
  printf("CHECK %s: update vs fp64 relRMS <= %.3e (max of min(%.0e, %.2g x baseline %.3e) and %.0f x floor %.3e); no "
         "element off by more than %.0e of max|y| and 1 ulp; maxAbs <= %.3e; vs baseline relRMS <= %.1e; headroom %.2fx on "
         "relRMS, %.2fx on maxAbs\n",
         c.ok ? "PASS" : "FAIL", c.relBar, TOL_REL_RMS, TOL_VS_BASELINE_ERR, c.baseRef.relRms, TOL_FLOOR_MULT,
         c.floor.relRms, TOL_MAX_REL, c.maxAbsBar, c.vsBaseBar, c.vsRef.relRms > 0 ? c.relBar / c.vsRef.relRms : INFINITY,
         c.vsRef.maxAbs > 0 ? c.maxAbsBar / c.vsRef.maxAbs : INFINITY);
}

static int sweep(Options o) {
  const long rowsList[] = {1, 2, 3, 15, 16, 17, 31, 33, 63, 64, 65, 127, 129, 255, 256, 257, 511, 513, 1000, 3392, 3393,
                           4097, 65537, 300001};
  const char* cases[][2] = {{"random", "typical"}, {"random", "wide"}, {"constant", "typical"}, {"zerow2", "typical"}, {"nanrows", "typical"}};
  int failed = 0, total = 0;
  printf("SWEEP %s: rows x case x pair type, every row checked (at most %d)\n", o.impl.c_str(), o.checkRows);
  for (const char* pair : {"bf16", "f32"})
    for (long rows : rowsList)
      for (auto& kase : cases) {
        o.rows = rows; o.inputCase = kase[0]; o.scales = kase[1]; o.pair = pair; ++o.seed;
        Problem p = makeProblem(o);
        const CheckResult c = check(o, p, impls().at(o.impl).first);
        failed += !c.ok; ++total;
        printf("%s %-4s rows %6zu %-8s %-7s: relRMS %.3e (bar %.3e) baseline %.3e  maxAbs/max|y| %.3e  vs baseline "
               "%.3e%s%s%s%s\n", c.ok ? "ok  " : "FAIL", pair, p.args.rows, kase[0], kase[1], c.vsRef.relRms, c.relBar,
               c.baseRef.relRms, c.vsRef.refMaxAbs > 0 ? c.vsRef.maxAbs / c.vsRef.refMaxAbs : 0.0, c.vsBaseRelRms,
               c.deterministic ? "" : "  NONDETERMINISTIC", c.zeroW2Exact ? "" : "  ZERO-W2 NOT EXACT",
               c.guardOk ? "" : "  WROTE PAST THE ROWS", c.poisonOk ? "" : "  NAN ROWS LEAK");
        freeProblem(p);
      }
  printf("SWEEP %s: %d of %d failed\n", failed ? "FAIL" : "PASS", failed, total);
  return failed ? 2 : 0;
}

struct Timing { std::vector<float> ms; };
static float pct(std::vector<float> v, double q) {
  std::sort(v.begin(), v.end());
  return v[(size_t)std::min<double>(v.size() - 1, std::floor(q * (v.size() - 1) + 0.5))];
}
// each launch timed alone: the copy that restores x runs before its start event
static void timeOnce(const Impl& f, const Problem& p, void* out, int warmup, int iters, Timing& t) {
  for (int i = 0; i < warmup; ++i) launch(f, p, out);
  std::vector<hipEvent_t> ev(2 * iters);
  for (auto& e : ev) HK(hipEventCreate(&e));
  for (int i = 0; i < iters; ++i) {
    HK(hipMemcpyAsync(out, p.xIn, p.bytes, hipMemcpyDeviceToDevice, STREAM));
    HK(hipEventRecord(ev[2 * i], STREAM));
    TransitionArgs a = p.args;
    a.x = static_cast<float*>(out);
    f(a);
    HK(hipEventRecord(ev[2 * i + 1], STREAM));
  }
  HK(hipEventSynchronize(ev.back()));
  for (int i = 0; i < iters; ++i) { float ms; HK(hipEventElapsedTime(&ms, ev[2 * i], ev[2 * i + 1])); t.ms.push_back(ms); }
  for (auto& e : ev) HK(hipEventDestroy(e));
}
static void report(const char* name, const Timing& t, const TransitionArgs& a) {
  const double flop = 4.0 * a.C * a.I * (double)a.rows, bytes = 2.0 * a.rows * a.C * (a.pairBf16 ? 2 : 4);
  const double med = pct(t.ms, 0.5), tflops = flop / (med * 1e-3) / 1e12;
  printf("TIME %-10s rows %zu: median %.3f ms (p10 %.3f, p90 %.3f, min %.3f; %zu launches)  %.1f TFLOP/s = %.2f%% of "
         "%.0f  %.0f GB/s of x\n", name, a.rows, med, pct(t.ms, 0.1), pct(t.ms, 0.9), pct(t.ms, 0.0), t.ms.size(), tflops,
         100 * tflops / PEAK_F16_TFLOPS, PEAK_F16_TFLOPS, bytes / (med * 1e-3) / 1e9);
}
// repeats interleave the baseline and the implementation (alternating which goes first), so drift hits both alike
static void timeAll(const Options& o, Problem& p) {
  std::vector<std::string> names = {"baseline"};
  if (o.impl != "baseline") names.push_back(o.impl);
  std::map<std::string, Timing> t;
  for (int r = 0; r < o.repeats; ++r) {
    for (size_t k = 0; k < names.size(); ++k) {
      const std::string& nm = names[(k + r) % names.size()];
      timeOnce(impls().at(nm).first, p, nm == "baseline" ? p.outBase : p.outImpl, o.warmup, o.iters, t[nm]);
    }
  }
  for (const auto& nm : names) report(nm.c_str(), t[nm], p.args);
  if (names.size() == 2)
    printf("RATIO %s / baseline median time: %.1f%%\n", o.impl.c_str(), 100 * pct(t[o.impl].ms, 0.5) / pct(t["baseline"].ms, 0.5));
}

int main(int argc, char** argv) {
  const Options o = parse(argc, argv);
  hipDeviceProp_t prop;
  HK(hipGetDeviceProperties(&prop, 0));
  printf("device %s (%s, %d CUs)  impl %s: %s\n", prop.name, prop.gcnArchName, prop.multiProcessorCount, o.impl.c_str(),
         impls().at(o.impl).second);
  if (o.sweep) return sweep(o);
  Problem p = makeProblem(o);
  printf("rows %zu  C %d  I %d  pair %s  inputs %s\n", p.args.rows, p.args.C, p.args.I, p.args.pairBf16 ? "bf16" : "f32",
         o.inputs.empty() ? (o.inputCase + " " + o.scales).c_str() : o.inputs.c_str());
  const CheckResult c = check(o, p, impls().at(o.impl).first);
  printCheck(o, p, c);
  if (!c.ok) {
    printf("not timed: the correctness check failed\n");
    return 2;
  }
  if (o.time) timeAll(o, p);
  return 0;
}

// the candidate, in this translation unit (build.sh)
#include TRANSITION_CANDIDATE_SOURCE
