// Triangle multiplication output-stage harness: cf-af3's triOutPK (the baseline) and a candidate behind one interface
// (tri_out.h), checked against an fp64 reference before anything is timed. README.md has the usage.
#include "../../../af3/src/flash.cuh"
#include "../../../af3/src/fusedtriangle.cuh"
#include "reference.cuh"
#include "tri_out.h"
#include <functional>
#include <map>

// The correctness bar (README.md, "Correctness"), on the update u = out - x of the checked pairs against fp64: relative
// RMS error at most TOL_VS_BASELINE_ERR (real activations) or TOL_VS_BASELINE_ERR_GEN (generated inputs) times the
// baseline's, never asked to be below TOL_FLOOR_MULT times the storage floor (the error of storing the exact x + u);
// no more elements off by more than TOL_MAX_REL of max |u| and one ulp of the output than the baseline has; the whole
// update against the baseline's within TOL_VS_BASELINE_REL_RMS or twice the floor rule's; the second run bitwise
// identical; nothing written past the pair; no non-finite value.
constexpr double TOL_VS_BASELINE_ERR = 1.0;
constexpr double TOL_VS_BASELINE_ERR_GEN = 1.05;
constexpr double TOL_FLOOR_MULT = 1.5;
constexpr double TOL_MAX_REL = 2e-2;
constexpr double TOL_VS_BASELINE_REL_RMS = 1e-2;
constexpr double PEAK_F16_TFLOPS = 2500.0;   // MI355X dense FP16 matrix, spec sheet
constexpr int C = TRI_C;
constexpr size_t SLACK = 4096;               // elements past the pair that must keep their contents

using Impl = std::function<void(const TriOutArgs&)>;

// cf-af3's call (pairtrack.cuh: the 128-channel fused path, triOut128 -> triOutRaw; triOutSets is A100-only)
static void runBaseline(const TriOutArgs& a) {
  PAIR16 = a.pairBf16;
  triOutRaw<__hip_bfloat16>(a.prod, a.cnScale, a.cnOffset, reinterpret_cast<const half*>(a.wout), nullptr,
                            reinterpret_cast<const half*>(a.t2), a.pair, a.n, a.np, a.cs);
}
static const std::map<std::string, std::pair<Impl, const char*>>& impls() {
  static const std::map<std::string, std::pair<Impl, const char*>> m = {
    {"baseline", {runBaseline, "triOutRaw -> triOutPK (cf-af3 on HIP)"}},
    {"candidate", {triOutCandidate, triOutCandidateName()}},
  };
  return m;
}

struct Options {
  int n = 1208, warmup = 3, iters = 10, repeats = 3;
  long checkRows = 1 << 16;
  std::string impl = "baseline", inputs, scales = "typical", inputCase = "random", pair;
  uint64_t seed = 1;
  bool time = true, sweep = false, padtest = false, noBaseline = false, refLn16 = false;
};
static void usage() {
  fprintf(stderr,
          "bench [--n=N] [--impl=baseline|candidate] [--pair=bf16|f32] [--scales=typical|wide] [--case=random|constant]\n"
          "      [--inputs=DUMP_DIR] [--seed=S] [--check-rows=K (0: all)] [--warmup=W] [--iters=I] [--repeats=P]\n"
          "      [--no-time] [--no-baseline]\n"
          "bench --sweep [--impl=...]     correctness only, over awkward sizes and every input case\n"
          "bench --padtest [--impl=...]   NaN and Inf in the plane's padding rows\n");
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
    else if (const char* v = val("--impl")) o.impl = v;
    else if (const char* v = val("--pair")) o.pair = v;
    else if (const char* v = val("--scales")) o.scales = v;
    else if (const char* v = val("--case")) o.inputCase = v;
    else if (const char* v = val("--inputs")) o.inputs = v;
    else if (const char* v = val("--seed")) o.seed = strtoull(v, nullptr, 10);
    else if (const char* v = val("--check-rows")) o.checkRows = atol(v);
    else if (const char* v = val("--warmup")) o.warmup = atoi(v);
    else if (const char* v = val("--iters")) o.iters = atoi(v);
    else if (const char* v = val("--repeats")) o.repeats = atoi(v);
    else if (!strcmp(s, "--ref=ln16")) {   // (see REF_LN16 in ../trimul/reference.cuh)
      setRefLn16K<<<1, 1>>>(true);
      HK(hipDeviceSynchronize());
      o.refLn16 = true;
    }
    else if (!strcmp(s, "--no-time")) o.time = false;
    else if (!strcmp(s, "--no-baseline")) o.noBaseline = true;
    else if (!strcmp(s, "--sweep")) o.sweep = true;
    else if (!strcmp(s, "--padtest")) o.padtest = true;
    else { fprintf(stderr, "unknown argument %s\n", s); usage(); }
  }
  if (!impls().count(o.impl)) { fprintf(stderr, "unknown --impl=%s\n", o.impl.c_str()); usage(); }
  if (o.scales != "typical" && o.scales != "wide") { fprintf(stderr, "unknown --scales=%s\n", o.scales.c_str()); usage(); }
  if (!o.pair.empty() && o.pair != "bf16" && o.pair != "f32") { fprintf(stderr, "unknown --pair=%s\n", o.pair.c_str()); usage(); }
  if (o.inputCase != "random" && o.inputCase != "constant") { fprintf(stderr, "unknown --case=%s\n", o.inputCase.c_str()); usage(); }
  if (!o.inputs.empty() && o.inputCase != "random") { fprintf(stderr, "--case applies to generated inputs only\n"); usage(); }
  if (o.noBaseline && o.time) { fprintf(stderr, "--no-baseline checks only: add --no-time\n"); usage(); }
  if (o.n < 1) { fprintf(stderr, "--n must be positive\n"); usage(); }
  return o;
}
// typical: a product of unit spread, gate logits of standard deviation 1; wide: a product 30 times that (the
// contraction sums n products) and gate logits of standard deviation 3
static InputScales scalesFor(const std::string& name) {
  if (name == "wide") return {30.f, 1.f, 1.f, 3.f};
  return {1.f, 1.f, 1.f, 1.f};
}

struct Problem {
  TriOutArgs args{};
  void *xIn = nullptr, *outBase = nullptr, *outImpl = nullptr, *outImpl2 = nullptr;
  size_t count = 0, total = 0, bytes = 0;   // the pair's elements, with the slack, and its bytes
  bool real = false;
};
template <class T>
static T* upload(const std::vector<T>& v) {   // (weights never freed: cached by address)
  T* d;
  HK(hipMalloc(&d, v.size() * sizeof(T)));
  HK(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}
// a compact [C][m*m] (or [m*m][C]) plane into the padded [C][np*np] ([np*np][C]) one, padding rows zero
template <class T>
static std::vector<T> padPlane(const std::vector<T>& v, int m, int np, bool channelMajor) {
  const size_t cs = (size_t)np * np;
  std::vector<T> o(cs * C);
  memset(o.data(), 0, o.size() * sizeof(T));
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < m; ++j)
      for (int c = 0; c < C; ++c) {
        const size_t from = (size_t)i * m + j, to = (size_t)i * np + j;
        if (channelMajor) o[(size_t)c * cs + to] = v[(size_t)c * m * m + from];
        else o[to * C + c] = v[from * C + c];
      }
  return o;
}
static Problem makeProblem(const Options& o) {
  Problem p;
  OutDump dump;
  bool bf16 = o.pair != "f32";
  int n = o.n;
  if (!o.inputs.empty()) {
    dump = readOutDump(o.inputs);
    n = dump.n; p.real = true;
    if (o.pair.empty()) bf16 = dump.bf16;
    if (bf16 && !dump.bf16) { fprintf(stderr, "--pair=bf16 would round an f32 dump\n"); exit(1); }
  }
  const int np = (n + 7) / 8 * 8;
  const size_t cs = (size_t)np * np, es = bf16 ? 2 : 4;
  p.count = (size_t)n * n * C; p.total = p.count + SLACK; p.bytes = p.total * es;
  for (void** b : {&p.xIn, &p.outBase, &p.outImpl, &p.outImpl2}) HK(hipMalloc(b, p.bytes));
  uint16_t* prod;
  __half* t2;
  HK(hipMalloc(&prod, cs * C * 2)); HK(hipMalloc(&t2, cs * C * 2));
  const InputScales s = scalesFor(o.scales);
  OutWeights w;
  // the slack past the pair: arbitrary bits, which must survive
  fillPairK<<<64, 256>>>(static_cast<char*>(p.xIn) + p.count * es, bf16, SLACK / C, s, o.seed + 99, false);
  if (!o.inputs.empty()) {
    if (bf16 == dump.bf16) {
      HK(hipMemcpy(p.xIn, dump.pair.data(), p.count * es, hipMemcpyHostToDevice));
    } else {
      std::vector<float> wide(p.count);
      for (size_t i = 0; i < wide.size(); ++i) {
        uint16_t b;
        memcpy(&b, dump.pair.data() + 2 * i, 2);
        wide[i] = bf16ToFloat(b);
      }
      HK(hipMemcpy(p.xIn, wide.data(), p.count * 4, hipMemcpyHostToDevice));
    }
    const std::vector<uint16_t> pp = padPlane(dump.prod, n, np, true);
    const std::vector<__half> tp = padPlane(dump.t2, n, np, false);
    HK(hipMemcpy(prod, pp.data(), cs * C * 2, hipMemcpyHostToDevice));
    HK(hipMemcpy(t2, tp.data(), cs * C * 2, hipMemcpyHostToDevice));
    w = dump.w;
  } else {
    fillPairK<<<4096, 256>>>(p.xIn, bf16, (size_t)n * n, {1.f, 1.f, 1.f, 1.f}, o.seed, false);
    fillProdK<<<4096, 256>>>(prod, cs, s.xScale, o.seed * 3 + 1);
    if (o.inputCase == "constant") {   // every channel of a row equal: a zero variance
      std::vector<uint16_t> h(cs * C);
      for (size_t q = 0; q < cs; ++q)
        for (int c = 0; c < C; ++c) h[(size_t)c * cs + q] = floatToBf16(3.f * normalAt(o.seed * 5, q));
      HK(hipMemcpy(prod, h.data(), h.size() * 2, hipMemcpyHostToDevice));
    }
    fillT2K<<<4096, 256>>>(t2, cs, s.gateScale, o.seed * 7 + 3);
    HK(hipGetLastError());
    w = makeOutWeights(s, o.seed * 7919 + 1);
  }
  HK(hipDeviceSynchronize());
  auto& a = p.args;
  a.prod = reinterpret_cast<const __hip_bfloat16*>(prod); a.t2 = t2; a.cnScale = upload(w.cnScale);
  a.cnOffset = upload(w.cnOffset); a.wout = upload(w.wout); a.pairBf16 = bf16; a.n = n; a.np = np; a.cs = cs; a.C = C;
  a.stream = STREAM;
  return p;
}
static void freeProblem(Problem& p) {
  for (void* b : {p.xIn, p.outBase, p.outImpl, p.outImpl2}) HK(hipFree(b));
  HK(hipFree((void*)p.args.prod)); HK(hipFree((void*)p.args.t2));
  p = Problem{};
}
// out = a copy of x (and its slack), then the implementation on it
static void launch(const Impl& f, const Problem& p, void* out) {
  HK(hipMemcpyAsync(out, p.xIn, p.bytes, hipMemcpyDeviceToDevice, STREAM));
  TriOutArgs a = p.args;
  a.pair = static_cast<float*>(out);
  f(a);
  HK(hipGetLastError());
}
static PairStats pairStats(const void* a, const void* b, const Problem& p) {
  PairStats* d;
  HK(hipMalloc(&d, sizeof(PairStats)));
  HK(hipMemset(d, 0, sizeof(PairStats)));
  pairStatsK<<<4096, 256>>>(a, b, p.xIn, p.args.pairBf16, p.count, p.total, p.xIn, d);
  HK(hipGetLastError());
  PairStats h;
  HK(hipMemcpy(&h, d, sizeof h, hipMemcpyDeviceToHost));
  HK(hipFree(d));
  return h;
}

struct ErrStats {
  double relRms = 0, floorRelRms = 0, maxAbs = 0, refMaxAbs = 0;
  unsigned long long nonFinite = 0, count = 0, big = 0, misround = 0;
};
static std::vector<size_t> checkedPairs(size_t pairs, long k) {
  std::vector<size_t> r;
  if (k <= 0 || pairs <= (size_t)k) {
    for (size_t i = 0; i < pairs; ++i) r.push_back(i);
    return r;
  }
  r = {0, 1, pairs - 2, pairs - 1};
  for (long i = 1; i < k; ++i) r.push_back(std::min(pairs - 1, pairs * i / k + i % 7));
  std::sort(r.begin(), r.end());
  r.erase(std::unique(r.begin(), r.end()), r.end());
  return r;
}
struct RefSet {
  std::vector<size_t> pairs;
  size_t* dPairs = nullptr;
  double* dRef = nullptr;
};
static RefSet reference(const Problem& p, long k) {
  RefSet r;
  const auto& a = p.args;
  r.pairs = checkedPairs((size_t)a.n * a.n, k);
  HK(hipMalloc(&r.dPairs, r.pairs.size() * sizeof(size_t)));
  HK(hipMalloc(&r.dRef, r.pairs.size() * C * sizeof(double)));
  HK(hipMemcpy(r.dPairs, r.pairs.data(), r.pairs.size() * sizeof(size_t), hipMemcpyHostToDevice));
  for (size_t at = 0; at < r.pairs.size(); at += 1u << 20) {
    const unsigned blocks = (unsigned)std::min<size_t>(1u << 20, r.pairs.size() - at);
    outReferenceK<<<blocks, C>>>(reinterpret_cast<const uint16_t*>(a.prod), a.t2, a.n, a.np, a.cs, a.cnScale, a.cnOffset,
                                 a.wout, r.dPairs + at, r.dRef + at * C);
    HK(hipGetLastError());
  }
  return r;
}
static ErrStats compareTo(const RefSet& r, const void* out, const Problem& p) {
  TensorStats* d;
  HK(hipMalloc(&d, sizeof(TensorStats)));
  HK(hipMemset(d, 0, sizeof(TensorStats)));
  outCompareK<<<4096, 256>>>(out, p.xIn, p.args.pairBf16, r.dRef, r.dPairs, r.pairs.size(), 0, 0, d);
  HK(hipGetLastError());
  TensorStats h;
  HK(hipMemcpy(&h, d, sizeof h, hipMemcpyDeviceToHost));
  outCompareK<<<4096, 256>>>(out, p.xIn, p.args.pairBf16, r.dRef, r.dPairs, r.pairs.size(), 1, TOL_MAX_REL * h.refMaxAbs, d);
  HK(hipGetLastError());
  HK(hipMemcpy(&h, d, sizeof h, hipMemcpyDeviceToHost));
  HK(hipFree(d));
  ErrStats e;
  e.relRms = h.sr > 0 ? std::sqrt(h.se / h.sr) : (h.se > 0 ? INFINITY : 0);
  e.floorRelRms = h.sr > 0 ? std::sqrt(h.sf / h.sr) : 0;
  e.maxAbs = h.maxAbs; e.refMaxAbs = h.refMaxAbs; e.nonFinite = h.nonFinite; e.count = h.count; e.big = h.big; e.misround = h.misround;
  return e;
}

struct CheckResult {
  size_t checked = 0;
  ErrStats base, mine;
  PairStats vsBase{}, repeat{};
  double bar = 0, vsBaseBar = 0, vsBaseRelRms = 0;
  bool deterministic = false, ok = false;
};
static CheckResult check(const Options& o, Problem& p, const Impl& impl) {
  CheckResult c;
  launch(o.noBaseline ? impl : impls().at("baseline").first, p, p.outBase);
  launch(impl, p, p.outImpl);
  launch(impl, p, p.outImpl2);
  HK(hipDeviceSynchronize());
  c.repeat = pairStats(p.outImpl2, p.outImpl, p);
  c.deterministic = c.repeat.bitsDiffer == 0;
  c.vsBase = pairStats(p.outImpl, p.outBase, p);
  c.vsBaseRelRms = c.vsBase.sb > 0 ? std::sqrt(c.vsBase.se / c.vsBase.sb) : (c.vsBase.se > 0 ? INFINITY : 0);
  RefSet r = reference(p, o.checkRows);
  c.checked = r.pairs.size();
  c.base = compareTo(r, p.outBase, p);
  c.mine = compareTo(r, p.outImpl, p);
  HK(hipFree(r.dPairs)); HK(hipFree(r.dRef));
  c.bar = std::max((p.real ? TOL_VS_BASELINE_ERR : TOL_VS_BASELINE_ERR_GEN) * c.base.relRms, TOL_FLOOR_MULT * c.mine.floorRelRms);
  c.vsBaseBar = std::max(TOL_VS_BASELINE_REL_RMS, 2 * TOL_FLOOR_MULT * c.mine.floorRelRms);
  c.ok = c.deterministic && c.mine.nonFinite == 0 && c.vsBase.nonFinite == 0 && c.vsBase.touched == 0 &&
         c.mine.big <= c.base.big && c.mine.relRms <= c.bar && c.vsBaseRelRms <= c.vsBaseBar;
  return c;
}
static void printCheck(const Options& o, const Problem& p, const CheckResult& c) {
  const auto& a = p.args;
  printf("correctness: %zu checked pairs of %zu (padded plane %d x %d); pair %s; inputs %s\n", c.checked, (size_t)a.n * a.n,
         a.np, a.np, a.pairBf16 ? "bf16" : "f32", o.inputs.empty() ? (o.inputCase + " " + o.scales).c_str() : o.inputs.c_str());
  if (o.noBaseline) printf("  (--no-baseline: the \"baseline\" lines below are the implementation itself)\n");
  printf("  update vs fp64: storage floor relRMS %.3e | baseline relRMS %.3e maxAbs/max|u| %.3e big %llu | %s relRMS %.3e "
         "maxAbs/max|u| %.3e big %llu non-finite %llu\n", c.mine.floorRelRms, c.base.relRms,
         c.base.refMaxAbs > 0 ? c.base.maxAbs / c.base.refMaxAbs : 0.0, c.base.big, o.impl.c_str(), c.mine.relRms,
         c.mine.refMaxAbs > 0 ? c.mine.maxAbs / c.mine.refMaxAbs : 0.0, c.mine.big, c.mine.nonFinite);
  printf("  %s vs baseline, all pairs: update relRMS %.3e (bar %.3e), %llu of %zu differ, non-finite %llu, slack written "
         "%llu; repeat run identical: %s\n", o.impl.c_str(), c.vsBaseRelRms, c.vsBaseBar, c.vsBase.bitsDiffer, p.count,
         c.vsBase.nonFinite, c.vsBase.touched, c.deterministic ? "yes" : "NO");
  printf("  outputs not x + the reference rounded once%s: baseline %llu, %s %llu of %llu\n", o.refLn16 ? " (--ref=ln16)" : "",
         c.base.misround, o.impl.c_str(), c.mine.misround, c.mine.count);
  printf("CHECK %s: update relRMS vs fp64 %.3e <= %.3e (max of %.2g x baseline %.3e, %.1f x floor %.3e); headroom %.2fx; "
         "error / baseline error %.6f\n",
         c.ok ? "PASS" : "FAIL", c.mine.relRms, c.bar, p.real ? TOL_VS_BASELINE_ERR : TOL_VS_BASELINE_ERR_GEN,
         c.base.relRms, TOL_FLOOR_MULT, c.mine.floorRelRms, c.bar / std::max(c.mine.relRms, 1e-300),
         c.base.relRms > 0 ? c.mine.relRms / c.base.relRms : 0.0);
}

static int sweep(Options o) {
  const int ns[] = {1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 100, 127, 129, 255, 257, 300};
  const char* cases[][2] = {{"random", "typical"}, {"random", "wide"}, {"constant", "typical"}};
  int failed = 0, total = 0;
  printf("SWEEP %s: n x case x pair type, every pair checked\n", o.impl.c_str());
  o.checkRows = 0;
  for (const char* pair : {"bf16", "f32"})
    for (int n : ns)
      for (auto& kase : cases) {
        o.n = n; o.inputCase = kase[0]; o.scales = kase[1]; o.pair = pair; ++o.seed;
        Problem p = makeProblem(o);
        const CheckResult c = check(o, p, impls().at(o.impl).first);
        failed += !c.ok; ++total;
        printf("%s %-4s n %4d %-8s %-7s: relRMS %.3e (bar %.3e) baseline %.3e  vs baseline %.3e%s\n", c.ok ? "ok  " : "FAIL",
               pair, n, kase[0], kase[1], c.mine.relRms, c.bar, c.base.relRms, c.vsBaseRelRms,
               c.deterministic ? "" : "  NONDETERMINISTIC");
        if (!c.ok) printCheck(o, p, c);
        freeProblem(p);
      }
  printf("SWEEP %s: %d of %d failed\n", failed ? "FAIL" : "PASS", failed, total);
  return failed ? 2 : 0;
}
// NaN, Inf and -Inf in the padding rows of the product and the gate: the pair must come out as without them
static int padtest(Options o) {
  int failed = 0;
  o.checkRows = 0;
  for (const char* pair : {"bf16", "f32"})
    for (int n : {33, 130, 301}) {
      o.n = n; o.pair = pair; ++o.seed;
      Problem p = makeProblem(o);
      const Impl& impl = impls().at(o.impl).first;
      launch(impl, p, p.outBase);   // (clean padding: the reference output)
      HK(hipDeviceSynchronize());
      poisonPaddingK<<<1024, 256>>>((uint16_t*)p.args.prod, (__half*)p.args.t2, n, p.args.np, p.args.cs);
      HK(hipGetLastError());
      launch(impl, p, p.outImpl);
      HK(hipDeviceSynchronize());
      const PairStats s = pairStats(p.outImpl, p.outBase, p);
      const bool ok = s.bitsDiffer == 0 && s.nonFinite == 0 && s.touched == 0;
      printf("PADTEST %s %s n %d (np %d): %llu elements differ from the clean-padding run, non-finite %llu, slack written %llu\n",
             ok ? "ok  " : "FAIL", pair, n, p.args.np, s.bitsDiffer, s.nonFinite, s.touched);
      failed += !ok;
      freeProblem(p);
    }
  printf("PADTEST %s: %d failed\n", failed ? "FAIL" : "PASS", failed);
  return failed ? 2 : 0;
}

struct Timing { std::vector<float> ms; };
static float pct(std::vector<float> v, double q) {
  std::sort(v.begin(), v.end());
  return v[(size_t)std::min<double>(v.size() - 1, std::floor(q * (v.size() - 1) + 0.5))];
}
// each launch timed alone: the copy that restores the pair runs before its start event
static void timeOnce(const Impl& f, const Problem& p, void* out, int warmup, int iters, Timing& t) {
  for (int i = 0; i < warmup; ++i) launch(f, p, out);
  std::vector<hipEvent_t> ev(2 * iters);
  for (auto& e : ev) HK(hipEventCreate(&e));
  for (int i = 0; i < iters; ++i) {
    HK(hipMemcpyAsync(out, p.xIn, p.bytes, hipMemcpyDeviceToDevice, STREAM));
    HK(hipEventRecord(ev[2 * i], STREAM));
    TriOutArgs a = p.args;
    a.pair = static_cast<float*>(out);
    f(a);
    HK(hipEventRecord(ev[2 * i + 1], STREAM));
  }
  HK(hipEventSynchronize(ev.back()));
  for (int i = 0; i < iters; ++i) { float ms; HK(hipEventElapsedTime(&ms, ev[2 * i], ev[2 * i + 1])); t.ms.push_back(ms); }
  for (auto& e : ev) HK(hipEventDestroy(e));
}
static void report(const char* name, const Timing& t, const Problem& p) {
  const auto& a = p.args;
  const double pairs = (double)a.n * a.n, flop = 2.0 * C * C * (double)a.cs;
  const double bytes = (double)a.cs * C * 2 + pairs * C * 2 + 2 * pairs * C * (a.pairBf16 ? 2 : 4);
  const double med = pct(t.ms, 0.5), tflops = flop / (med * 1e-3) / 1e12;
  printf("TIME %-10s n %d: median %.3f ms (p10 %.3f, p90 %.3f, min %.3f; %zu launches)  %.1f TFLOP/s = %.2f%% of %.0f  "
         "%.0f GB/s\n", name, a.n, med, pct(t.ms, 0.1), pct(t.ms, 0.9), pct(t.ms, 0.0), t.ms.size(), tflops,
         100 * tflops / PEAK_F16_TFLOPS, PEAK_F16_TFLOPS, bytes / (med * 1e-3) / 1e9);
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
  for (const auto& nm : names) report(nm.c_str(), t[nm], p);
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
  if (o.padtest) return padtest(o);
  Problem p = makeProblem(o);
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
#include TRIOUT_CANDIDATE_SOURCE
