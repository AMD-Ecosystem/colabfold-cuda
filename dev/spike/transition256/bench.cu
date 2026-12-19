// 256-channel transition harness: cf-ef2's widening kernel transitionUpK (the baseline) and a candidate behind one
// interface (transition256.h), checked against an fp64 reference before anything is timed. README.md has the usage.
#include "../../../af3/src/flash.cuh"
#include "../../../af3/src/fused256.cuh"
#include "reference.cuh"
#include "transition256.h"
#include <functional>
#include <map>

// The correctness bar (README.md, "Correctness"), fixed before any candidate was measured. On the checked rows
// against fp64: relative RMS error at most TOL_REL_RMS and at most TOL_VS_BASELINE_ERR times the baseline's, never
// asked to be below TOL_FLOOR_MULT times the f16 storage floor; max abs error at most TOL_MAX_REL of max |ref|. On
// every row against the baseline: relative RMS difference at most TOL_VS_BASELINE_MULT times the baseline's own error
// against fp64, and at most TOL_VS_BASELINE_CAP. Every output element written, nothing past the output written, no
// non-finite value, repeat runs bitwise identical.
constexpr double TOL_REL_RMS = 1e-2;
constexpr double TOL_VS_BASELINE_ERR = 1.5;
constexpr double TOL_FLOOR_MULT = 3;
constexpr double TOL_MAX_REL = 5e-2;
constexpr double TOL_VS_BASELINE_MULT = 2;
constexpr double TOL_VS_BASELINE_CAP = 2e-3;
constexpr double PEAK_F16_TFLOPS = 2500.0;   // MI355X dense FP16 matrix, spec sheet
constexpr int C_PAIR = 256, I_PAIR = 1024;   // ESMFold2's pair transition (factor 4)
constexpr size_t SLACK = 4096;               // output elements past rows x I that must stay untouched
constexpr uint16_t SENTINEL = 0x7e00;        // an f16 NaN: an element left unwritten reads as non-finite

using Impl = std::function<void(const TransUpArgs&)>;

// cf-ef2's call on AMD GPUs (ef2/src/trunk.cuh transition256 -> fused256.cuh transitionUp<8>: transitionUpK<256, 8>
// on an f32 pair, W1 tiled by tileTransitionUp); a bf16 pair through the same kernel with PT = bf16
static void runBaseline(const TransUpArgs& a) {
  static std::map<const __half*, half*> tiles;   // (the harness never frees a weight)
  auto it = tiles.find(a.w1);
  if (it == tiles.end()) {
    half* t;
    HK(hipMalloc(&t, (size_t)a.C * 2 * a.I * sizeof(half)));
    tileTransitionUp(reinterpret_cast<const half*>(a.w1), a.C, a.I, t);
    it = tiles.emplace(a.w1, t).first;
  }
  constexpr int C = 256, WARPS = 8, R = 16 * WARPS;
  constexpr size_t smem = transitionUpSmem<C, WARPS>();
  if (a.C != C) { fprintf(stderr, "the baseline is C 256 only\n"); exit(1); }
  const unsigned blocks = (unsigned)((a.rows + R - 1) / R);
  half* g = reinterpret_cast<half*>(a.gated);
  if (a.pairBf16) {
    static bool attr = false;
    if (!attr) { smemAttr((transitionUpK<C, WARPS, 32, 1, __nv_bfloat16>), (int)smem); attr = true; }
    transitionUpK<C, WARPS, 32, 1, __nv_bfloat16><<<blocks, 32 * WARPS, smem, STREAM>>>(a.x, a.lnScale, a.lnOffset, it->second, g, a.rows, a.I);
  } else {
    static bool attr = false;
    if (!attr) { smemAttr((transitionUpK<C, WARPS>), (int)smem); attr = true; }
    transitionUpK<C, WARPS><<<blocks, 32 * WARPS, smem, STREAM>>>(a.x, a.lnScale, a.lnOffset, it->second, g, a.rows, a.I);
  }
}
static const std::map<std::string, std::pair<Impl, const char*>>& impls() {
  static const std::map<std::string, std::pair<Impl, const char*>> m = {
    {"baseline", {runBaseline, "transitionUpK<256, 8> (cf-ef2 on HIP)"}},
    {"candidate", {transUpCandidate, transUpCandidateName()}},
  };
  return m;
}

struct Options {
  long rows = -1;              // -1: n * n
  int n = 1208, warmup = 3, iters = 10, repeats = 3, checkRows = 1024;
  std::string impl = "baseline", inputs, scales = "typical", inputCase = "random", pair;   // pair: "" is f32, or a dump's own
  uint64_t seed = 1;
  bool time = true, sweep = false, noBaseline = false;
};
static void usage() {
  fprintf(stderr,
          "bench [--n=N | --rows=R] [--impl=baseline|candidate] [--pair=f32|bf16] [--scales=typical|wide]\n"
          "      [--case=random|constant|zerob] [--inputs=DUMP_DIR] [--seed=S] [--check-rows=K] [--warmup=W]\n"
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
  if (o.inputCase != "random" && o.inputCase != "constant" && o.inputCase != "zerob") {
    fprintf(stderr, "unknown --case=%s\n", o.inputCase.c_str()); usage();
  }
  if (!o.inputs.empty() && o.inputCase != "random") { fprintf(stderr, "--case applies to generated inputs only\n"); usage(); }
  if (o.noBaseline && o.time) { fprintf(stderr, "--no-baseline checks only: add --no-time\n"); usage(); }
  return o;
}
static InputScales scalesFor(const std::string& name) {
  // typical: LayerNorm'd rows of about unit size into W1 of unit gain; wide: pre-activations of standard deviation
  // about 3 (the SiLU's saturated ends) and input channels 20 times the others
  if (name == "wide") return {4.f, 20.f, 3.f};
  return {1.f, 1.f, 1.f};
}

struct Problem {
  TransUpArgs args{};
  void* x = nullptr;
  __half *outBase = nullptr, *outImpl = nullptr, *outImpl2 = nullptr;
  size_t outCount = 0;   // rows x I + SLACK
  HostWeights w;
};
static void uploadWeights(Problem& p) {   // (never freed: see TransUpArgs)
  float *sc, *of;
  __half* w1;
  HK(hipMalloc(&sc, p.w.lnScale.size() * 4)); HK(hipMalloc(&of, p.w.lnOffset.size() * 4));
  HK(hipMalloc(&w1, p.w.w1.size() * 2));
  HK(hipMemcpy(sc, p.w.lnScale.data(), p.w.lnScale.size() * 4, hipMemcpyHostToDevice));
  HK(hipMemcpy(of, p.w.lnOffset.data(), p.w.lnOffset.size() * 4, hipMemcpyHostToDevice));
  HK(hipMemcpy(w1, p.w.w1.data(), p.w.w1.size() * 2, hipMemcpyHostToDevice));
  p.args.lnScale = sc; p.args.lnOffset = of; p.args.w1 = w1;
}
static Problem makeProblem(const Options& o) {
  Problem p;
  Dump dump;
  bool bf16 = o.pair == "bf16";
  int C = C_PAIR, I = I_PAIR;
  if (!o.inputs.empty()) {
    dump = readDump(o.inputs); C = dump.C; I = dump.I;
    if (o.pair.empty()) bf16 = dump.bf16;
    if (bf16 && !dump.bf16) { fprintf(stderr, "--pair=bf16 would round an f32 dump\n"); exit(1); }
  }
  const size_t rows = o.rows > 0 ? (size_t)o.rows : !o.inputs.empty() ? dump.rows : (size_t)o.n * o.n;
  if (!o.inputs.empty() && rows > dump.rows) { fprintf(stderr, "the dump has %zu rows, %zu asked\n", dump.rows, rows); exit(1); }
  const size_t xBytes = rows * C * (bf16 ? 2 : 4);
  HK(hipMalloc(&p.x, xBytes));
  p.outCount = rows * I + SLACK;
  for (__half** b : {&p.outBase, &p.outImpl, &p.outImpl2}) HK(hipMalloc(b, p.outCount * 2));
  const InputScales s = scalesFor(o.scales);
  if (!o.inputs.empty()) {
    if (bf16 == dump.bf16) {
      HK(hipMemcpy(p.x, dump.x.data(), xBytes, hipMemcpyHostToDevice));
    } else {   // a bf16 dump stored as f32, exactly
      std::vector<float> wide(rows * C);
      for (size_t i = 0; i < wide.size(); ++i) { uint16_t b; memcpy(&b, dump.x.data() + 2 * i, 2); wide[i] = bf16ToFloat(b); }
      HK(hipMemcpy(p.x, wide.data(), xBytes, hipMemcpyHostToDevice));
    }
    p.w = dump.w;
  } else {
    fillXK<<<4096, 256>>>(p.x, bf16, rows, C, s, o.seed, o.inputCase == "constant");
    HK(hipGetLastError());
    p.w = makeWeights(C, I, s, o.seed * 7919 + 1, o.inputCase == "zerob");
  }
  uploadWeights(p);
  HK(hipDeviceSynchronize());
  p.args.x = static_cast<const float*>(p.x);
  p.args.pairBf16 = bf16; p.args.rows = rows; p.args.C = C; p.args.I = I; p.args.stream = STREAM;
  return p;
}
static void freeProblem(Problem& p) {
  HK(hipFree(p.x));
  for (__half* b : {p.outBase, p.outImpl, p.outImpl2}) HK(hipFree(b));
  p = Problem{};
}
__global__ void fillSentinelK(uint16_t* p, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = SENTINEL;
}
// the output buffer filled with the sentinel, then the implementation into it
static void launch(const Impl& f, const Problem& p, __half* out) {
  fillSentinelK<<<4096, 256, 0, STREAM>>>(reinterpret_cast<uint16_t*>(out), p.outCount);
  TransUpArgs a = p.args;
  a.gated = out;
  f(a);
  HK(hipGetLastError());
}

// Whole-output statistics on the device over the rows x I outputs: a against b (sum (a - b)^2, sum b^2, max |a - b|),
// a's non-finite elements, elements whose bits differ; and the slack past them not holding the sentinel
struct WholeStats {
  double se, sb, maxAbs;
  unsigned long long nonFinite, bitsDiffer, slackWritten;
};
__global__ void wholeStatsK(const __half* a, const __half* b, size_t count, size_t slack, WholeStats* out) {
  double se = 0, sb = 0, mx = 0;
  unsigned long long nf = 0, diff = 0, sl = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count + slack; i += (size_t)gridDim.x * blockDim.x) {
    const uint16_t ua = reinterpret_cast<const uint16_t*>(a)[i], ub = reinterpret_cast<const uint16_t*>(b)[i];
    if (i >= count) { sl += ua != SENTINEL; continue; }
    diff += ua != ub;
    const float va = __half2float(a[i]), vb = __half2float(b[i]);
    if (!isfinite(va)) { ++nf; continue; }
    const double d = (double)va - vb;
    se += d * d; sb += (double)vb * vb; mx = fmax(mx, fabs(d));
  }
  for (int o = warpSize / 2; o; o >>= 1) {
    se += __shfl_xor(se, o); sb += __shfl_xor(sb, o); mx = fmax(mx, __shfl_xor(mx, o));
    nf += __shfl_xor(nf, o); diff += __shfl_xor(diff, o); sl += __shfl_xor(sl, o);
  }
  if ((threadIdx.x & (warpSize - 1)) == 0) {
    atomicAdd(&out->se, se); atomicAdd(&out->sb, sb); atomicAdd(&out->nonFinite, nf); atomicAdd(&out->bitsDiffer, diff);
    atomicAdd(&out->slackWritten, sl);
    atomicMax(reinterpret_cast<unsigned long long*>(&out->maxAbs), (unsigned long long)__double_as_longlong(mx));
  }
}
static WholeStats wholeStats(const __half* a, const __half* b, const Problem& p) {
  WholeStats* d;
  HK(hipMalloc(&d, sizeof(WholeStats)));
  HK(hipMemset(d, 0, sizeof(WholeStats)));
  wholeStatsK<<<4096, 256>>>(a, b, p.args.rows * p.args.I, SLACK, d);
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
static std::vector<double> fetchInputRows(const Problem& p, const std::vector<size_t>& rows) {
  const int C = p.args.C;
  const size_t es = p.args.pairBf16 ? 2 : 4;
  std::vector<char> raw(rows.size() * C * es);
  for (size_t k = 0; k < rows.size(); ++k)
    HK(hipMemcpy(raw.data() + k * C * es, static_cast<const char*>(p.x) + rows[k] * C * es, C * es, hipMemcpyDeviceToHost));
  std::vector<double> v(rows.size() * C);
  for (size_t i = 0; i < v.size(); ++i) {
    if (p.args.pairBf16) { uint16_t b; memcpy(&b, raw.data() + 2 * i, 2); v[i] = bf16ToFloat(b); }
    else { float f; memcpy(&f, raw.data() + 4 * i, 4); v[i] = f; }
  }
  return v;
}
static std::vector<double> fetchOutputRows(const __half* d, const Problem& p, const std::vector<size_t>& rows) {
  const int I = p.args.I;
  std::vector<__half> raw(rows.size() * I);
  for (size_t k = 0; k < rows.size(); ++k) HK(hipMemcpy(raw.data() + k * I, d + rows[k] * I, I * 2, hipMemcpyDeviceToHost));
  std::vector<double> v(raw.size());
  for (size_t i = 0; i < v.size(); ++i) v[i] = __half2float(raw[i]);
  return v;
}

struct CheckResult {
  std::vector<size_t> rows;
  ErrStats floor, baseRef, vsRef;
  WholeStats vsBase{}, repeat{};
  double relBar = 0, vsBaseBar = 0, vsBaseRelRms = 0;
  bool deterministic = false, zeroExact = true, ok = false;
};
static CheckResult check(const Options& o, Problem& p, const Impl& impl) {
  CheckResult c;
  // (--no-baseline: the implementation stands in for the baseline, so only the fixed bar and the fp64 numbers bind)
  launch(o.noBaseline ? impl : impls().at("baseline").first, p, p.outBase);
  launch(impl, p, p.outImpl);
  launch(impl, p, p.outImpl2);
  HK(hipDeviceSynchronize());
  c.repeat = wholeStats(p.outImpl2, p.outImpl, p);
  c.deterministic = c.repeat.bitsDiffer == 0 && c.repeat.slackWritten == 0;
  c.vsBase = wholeStats(p.outImpl, p.outBase, p);
  c.vsBaseRelRms = c.vsBase.sb > 0 ? std::sqrt(c.vsBase.se / c.vsBase.sb) : (c.vsBase.se > 0 ? INFINITY : 0);
  c.rows = checkedRows(p.args.rows, o.checkRows);
  const int C = p.args.C, I = p.args.I;
  const std::vector<double> x = fetchInputRows(p, c.rows), base = fetchOutputRows(p.outBase, p, c.rows),
                            mine = fetchOutputRows(p.outImpl, p, c.rows);
  std::vector<double> ref(c.rows.size() * I), floor(ref.size());
  for (size_t k = 0; k < c.rows.size(); ++k) referenceRow(&x[k * C], C, I, p.w, &ref[k * I]);
  for (size_t i = 0; i < ref.size(); ++i) {
    floor[i] = __half2float(__float2half((float)ref[i]));
    if (o.inputCase == "zerob" && (mine[i] != 0 || base[i] != 0)) c.zeroExact = false;
  }
  c.floor = compareToRef(floor, ref);
  c.baseRef = compareToRef(base, ref);
  c.vsRef = compareToRef(mine, ref);
  c.relBar = std::min(TOL_REL_RMS, std::max(TOL_VS_BASELINE_ERR * c.baseRef.relRms, TOL_FLOOR_MULT * c.floor.relRms));
  c.vsBaseBar = std::min(TOL_VS_BASELINE_CAP, TOL_VS_BASELINE_MULT * c.baseRef.relRms);
  const bool zero = o.inputCase == "zerob";
  c.ok = c.vsRef.nonFinite == 0 && c.vsBase.nonFinite == 0 && c.vsBase.slackWritten == 0 && c.deterministic &&
         c.zeroExact && (zero || (c.vsRef.relRms <= c.relBar && c.vsRef.maxAbs <= TOL_MAX_REL * c.vsRef.refMaxAbs &&
                                  (o.noBaseline || c.vsBaseRelRms <= c.vsBaseBar)));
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
  printErr("f16 storage floor", c.floor);
  printErr("baseline vs fp64", c.baseRef);
  printErr((o.impl + " vs fp64").c_str(), c.vsRef);
  printf("  %s vs baseline, all rows: relRMS %.3e, maxAbs %.3e, %llu of %zu elements differ, non-finite %llu, "
         "elements past the output written %llu\n", o.impl.c_str(), c.vsBaseRelRms, c.vsBase.maxAbs, c.vsBase.bitsDiffer,
         p.args.rows * p.args.I, c.vsBase.nonFinite, c.vsBase.slackWritten);
  printf("  %s repeat run identical: %s\n", o.impl.c_str(), c.deterministic ? "yes" : "NO");
  if (o.inputCase == "zerob") printf("  linear half of W1 zero, every output zero: %s\n", c.zeroExact ? "yes" : "NO");
  printf("CHECK %s: vs fp64 relRMS <= %.3e (min of %.0e and max(%.2g x baseline %.3e, %.0f x floor %.3e)), maxAbs/max|ref| "
         "<= %.0e; vs baseline all rows relRMS <= %.3e (min of %.0e and %.0f x baseline); headroom %.2fx on relRMS\n",
         c.ok ? "PASS" : "FAIL", c.relBar, TOL_REL_RMS, TOL_VS_BASELINE_ERR, c.baseRef.relRms, TOL_FLOOR_MULT,
         c.floor.relRms, TOL_MAX_REL, c.vsBaseBar, TOL_VS_BASELINE_CAP, TOL_VS_BASELINE_MULT,
         c.vsRef.relRms > 0 ? c.relBar / c.vsRef.relRms : INFINITY);
}

static int sweep(Options o) {
  const long rowsList[] = {1, 2, 3, 15, 16, 17, 31, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 513, 1000, 4097,
                           65537, 300001};
  const char* cases[][2] = {{"random", "typical"}, {"random", "wide"}, {"constant", "typical"}, {"zerob", "typical"}};
  int failed = 0, total = 0;
  printf("SWEEP %s: rows x case x pair type, every row checked (at most %d)\n", o.impl.c_str(), o.checkRows);
  for (const char* pair : {"f32", "bf16"})
    for (long rows : rowsList)
      for (auto& kase : cases) {
        o.rows = rows; o.inputCase = kase[0]; o.scales = kase[1]; o.pair = pair; ++o.seed;
        Problem p = makeProblem(o);
        const CheckResult c = check(o, p, impls().at(o.impl).first);
        failed += !c.ok; ++total;
        printf("%s %-4s rows %6zu %-8s %-7s: relRMS %.3e (bar %.3e) baseline %.3e  maxAbs/max|ref| %.3e  vs baseline "
               "%.3e (bar %.3e)%s%s%s\n", c.ok ? "ok  " : "FAIL", pair, p.args.rows, kase[0], kase[1], c.vsRef.relRms,
               c.relBar, c.baseRef.relRms, c.vsRef.refMaxAbs > 0 ? c.vsRef.maxAbs / c.vsRef.refMaxAbs : 0.0,
               c.vsBaseRelRms, c.vsBaseBar, c.deterministic ? "" : "  NONDETERMINISTIC",
               c.zeroExact ? "" : "  ZERO NOT EXACT", c.vsBase.slackWritten ? "  WROTE PAST THE OUTPUT" : "");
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
static void timeOnce(const Impl& f, const Problem& p, __half* out, int warmup, int iters, Timing& t) {
  TransUpArgs a = p.args;
  a.gated = out;
  for (int i = 0; i < warmup; ++i) f(a);
  std::vector<hipEvent_t> ev(iters + 1);
  for (auto& e : ev) HK(hipEventCreate(&e));
  HK(hipEventRecord(ev[0], STREAM));
  for (int i = 0; i < iters; ++i) { f(a); HK(hipEventRecord(ev[i + 1], STREAM)); }
  HK(hipEventSynchronize(ev[iters]));
  for (int i = 0; i < iters; ++i) { float ms; HK(hipEventElapsedTime(&ms, ev[i], ev[i + 1])); t.ms.push_back(ms); }
  for (auto& e : ev) HK(hipEventDestroy(e));
}
static void report(const char* name, const Timing& t, const TransUpArgs& a) {
  const double flop = 4.0 * a.C * a.I * (double)a.rows, bytes = (double)a.rows * (a.C * (a.pairBf16 ? 2 : 4) + 2 * a.I);
  const double med = pct(t.ms, 0.5), tflops = flop / (med * 1e-3) / 1e12;
  printf("TIME %-10s rows %zu: median %.3f ms (p10 %.3f, p90 %.3f, min %.3f; %zu launches)  %.1f TFLOP/s = %.2f%% of "
         "%.0f  %.0f GB/s of x and the output\n", name, a.rows, med, pct(t.ms, 0.1), pct(t.ms, 0.9), pct(t.ms, 0.0),
         t.ms.size(), tflops, 100 * tflops / PEAK_F16_TFLOPS, PEAK_F16_TFLOPS, bytes / (med * 1e-3) / 1e9);
}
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
#include TRANSUP_CANDIDATE_SOURCE
