// Grid attention output-projection harness: cf-af3's gridOutK (the baseline) and a candidate behind one interface
// (grid_out.h), checked against an fp64 reference before anything is timed. README.md has the usage.
#include "../../../af3/src/flash.cuh"
#include "../../../af3/src/fusedtriangle.cuh"
#include "reference.cuh"
#include "grid_out.h"
#include <functional>
#include <map>

// The correctness bar (README.md, "Correctness"), on the update u = out - x of the call's checked pairs against fp64:
// relative RMS error at most TOL_VS_BASELINE_ERR (real activations) or TOL_VS_BASELINE_ERR_GEN (generated inputs) times
// the baseline's, never asked to be below TOL_FLOOR_MULT times the storage floor (the error of storing the exact x + u);
// no more elements off by more than TOL_MAX_REL of max |u| and one ulp of the output than the baseline has; the whole
// update against the baseline's within TOL_VS_BASELINE_REL_RMS or twice the floor rule's; the second run bitwise
// identical; no pair outside the call and nothing past the pair written; no non-finite value.
constexpr double TOL_VS_BASELINE_ERR = 1.0;
constexpr double TOL_VS_BASELINE_ERR_GEN = 1.05;
constexpr double TOL_FLOOR_MULT = 1.5;
constexpr double TOL_MAX_REL = 2e-2;
constexpr double TOL_VS_BASELINE_REL_RMS = 1e-2;
constexpr double PEAK_F16_TFLOPS = 2500.0;   // MI355X dense FP16 matrix, spec sheet
constexpr int C = TRI_C;
constexpr size_t SLACK = 4096;               // elements past the pair that must keep their contents
constexpr size_t GATHERED_SLACK_ROWS = 64;   // rows past the call's in the gathered buffer, NaN and Inf

using Impl = std::function<void(const GridOutArgs&)>;

// cf-af3's call (gridOut128 -> gridOutRaw on HIP: the B200 form and gridOutSets, A100-only, never taken there)
static void runBaseline(const GridOutArgs& a) {
  PAIR16 = a.pairBf16;
  gridOutRaw<128>(reinterpret_cast<const half*>(a.gathered), reinterpret_cast<const half*>(a.wout), a.ob, a.pair, a.n, a.q0,
                  a.rows, a.tr);
}
static const std::map<std::string, std::pair<Impl, const char*>>& impls() {
  static const std::map<std::string, std::pair<Impl, const char*>> m = {
    {"baseline", {runBaseline, "gridOutRaw -> gridOutK (cf-af3 on HIP)"}},
    {"candidate", {gridOutCandidate, gridOutCandidateName()}},
  };
  return m;
}

struct Options {
  int n = 1208, chunk = 0, warmup = 2, iters = 5, repeats = 3;   // chunk 0: cf-af3's grid rows a chunk
  long checkRows = 1 << 16;
  std::string impl = "baseline", inputs, pair;
  float scale = 1.f;
  uint64_t seed = 1;
  bool tr = false, ob = false, time = true, sweep = false, noBaseline = false;
};
static void usage() {
  fprintf(stderr,
          "bench [--n=N] [--impl=baseline|candidate] [--pair=bf16|f32] [--tr=0|1] [--ob=0|1] [--scale=S] [--chunk=TOKENS]\n"
          "      [--inputs=DUMP_DIR] [--seed=S] [--check-rows=K (0: all)] [--warmup=W] [--iters=I] [--repeats=P]\n"
          "      [--no-time] [--no-baseline]\n"
          "bench --sweep [--impl=...]     correctness only, over awkward sizes and every call form\n");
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
    else if (const char* v = val("--tr")) o.tr = atoi(v);
    else if (const char* v = val("--ob")) o.ob = atoi(v);
    else if (const char* v = val("--scale")) o.scale = (float)atof(v);
    else if (const char* v = val("--chunk")) o.chunk = atoi(v);
    else if (const char* v = val("--inputs")) o.inputs = v;
    else if (const char* v = val("--seed")) o.seed = strtoull(v, nullptr, 10);
    else if (const char* v = val("--check-rows")) o.checkRows = atol(v);
    else if (const char* v = val("--warmup")) o.warmup = atoi(v);
    else if (const char* v = val("--iters")) o.iters = atoi(v);
    else if (const char* v = val("--repeats")) o.repeats = atoi(v);
    else if (!strcmp(s, "--no-time")) o.time = false;
    else if (!strcmp(s, "--no-baseline")) o.noBaseline = true;
    else if (!strcmp(s, "--sweep")) o.sweep = true;
    else { fprintf(stderr, "unknown argument %s\n", s); usage(); }
  }
  if (!impls().count(o.impl)) { fprintf(stderr, "unknown --impl=%s\n", o.impl.c_str()); usage(); }
  if (!o.pair.empty() && o.pair != "bf16" && o.pair != "f32") { fprintf(stderr, "unknown --pair=%s\n", o.pair.c_str()); usage(); }
  if (o.noBaseline && o.time) { fprintf(stderr, "--no-baseline checks only: add --no-time\n"); usage(); }
  if (o.n < 1) { fprintf(stderr, "--n must be positive\n"); usage(); }
  return o;
}
// cf-af3's grid rows a chunk (pairtrack.cuh, gridAttention) with room to spare: max(256, 2^19 / n), at most n
static int defaultChunk(int n) { return std::min(n, std::max(256, (1 << 19) / n)); }

struct Problem {
  GridOutArgs args{};
  void *xIn = nullptr, *outBase = nullptr, *outImpl = nullptr, *outImpl2 = nullptr;
  __half* gathered = nullptr;
  size_t count = 0, total = 0, bytes = 0, gatheredRows = 0;
  int chunk = 0;
  bool real = false;
};
template <class T>
static T* upload(const std::vector<T>& v) {   // (weights never freed: cached by address)
  T* d;
  HK(hipMalloc(&d, v.size() * sizeof(T)));
  HK(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}
static Problem makeProblem(const Options& o) {
  Problem p;
  GridOutDump dump;
  bool bf16 = o.pair != "f32", tr = o.tr;
  int n = o.n;
  if (!o.inputs.empty()) {
    dump = readGridOutDump(o.inputs);
    n = dump.n; tr = dump.tr; p.real = true;
    if (o.pair.empty()) bf16 = dump.bf16;
    if (bf16 && !dump.bf16) { fprintf(stderr, "--pair=bf16 would round an f32 dump\n"); exit(1); }
  }
  p.chunk = !o.inputs.empty() ? dump.gridRows : o.chunk > 0 ? std::min(o.chunk, n) : defaultChunk(n);
  const size_t es = bf16 ? 2 : 4;
  p.count = (size_t)n * n * C; p.total = p.count + SLACK; p.bytes = p.total * es;
  for (void** b : {&p.xIn, &p.outBase, &p.outImpl, &p.outImpl2}) HK(hipMalloc(b, p.bytes));
  p.gatheredRows = (size_t)p.chunk * n;
  HK(hipMalloc(&p.gathered, (p.gatheredRows + GATHERED_SLACK_ROWS) * C * 2));
  fillPairK<<<64, 256>>>(static_cast<char*>(p.xIn) + p.count * es, bf16, SLACK / C, {1.f, 1.f, 1.f, 1.f}, o.seed + 99, false);
  std::vector<__half> wout;
  std::vector<float> ob;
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
    fillGatheredK<<<1024, 256>>>(p.gathered, 0, p.gatheredRows + GATHERED_SLACK_ROWS, 0.f, 0);
    HK(hipMemcpy(p.gathered, dump.gathered.data(), dump.gathered.size() * 2, hipMemcpyHostToDevice));
    wout = dump.wout; ob = dump.ob;
  } else {
    fillPairK<<<4096, 256>>>(p.xIn, bf16, (size_t)n * n, {1.f, 1.f, 1.f, 1.f}, o.seed, false);
    fillGatheredK<<<4096, 256>>>(p.gathered, p.gatheredRows, p.gatheredRows + GATHERED_SLACK_ROWS, 0.5f * o.scale, o.seed * 3 + 1);
    wout.resize((size_t)C * C);
    for (size_t i = 0; i < wout.size(); ++i) wout[i] = __float2half(normalAt(o.seed * 7 + 2, i) / std::sqrt((float)C));
    if (o.ob) {
      ob.resize(C);
      for (int c = 0; c < C; ++c) ob[c] = 0.1f * normalAt(o.seed * 7 + 5, c);
    }
  }
  HK(hipGetLastError());
  HK(hipDeviceSynchronize());
  auto& a = p.args;
  a.gathered = p.gathered; a.wout = upload(wout); a.ob = ob.empty() ? nullptr : upload(ob); a.pairBf16 = bf16; a.n = n;
  a.tr = tr; a.C = C; a.stream = STREAM;
  return p;
}
static void freeProblem(Problem& p) {
  for (void* b : {p.xIn, p.outBase, p.outImpl, p.outImpl2}) HK(hipFree(b));
  HK(hipFree(p.gathered));
  p = Problem{};
}
// the call for grid rows r0 .. r0 + chunk: the gathered buffer's first rows
static GridOutArgs callAt(const Problem& p, int r0, void* out) {
  GridOutArgs a = p.args;
  a.q0 = (size_t)r0 * a.n;
  a.rows = (size_t)std::min(p.chunk, a.n - r0) * a.n;
  a.pair = static_cast<float*>(out);
  return a;
}
static void launch(const Impl& f, const Problem& p, int r0, void* out) {
  HK(hipMemcpyAsync(out, p.xIn, p.bytes, hipMemcpyDeviceToDevice, STREAM));
  f(callAt(p, r0, out));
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
static unsigned long long outsideTouched(const void* out, const Problem& p, const GridOutArgs& a) {
  unsigned long long* d;
  HK(hipMalloc(&d, sizeof *d));
  HK(hipMemset(d, 0, sizeof *d));
  outsideTouchedK<<<4096, 256>>>(out, p.xIn, a.pairBf16, a.n, a.q0, a.rows, a.tr, d);
  HK(hipGetLastError());
  unsigned long long h;
  HK(hipMemcpy(&h, d, sizeof h, hipMemcpyDeviceToHost));
  HK(hipFree(d));
  return h;
}

struct ErrStats {
  double relRms = 0, floorRelRms = 0, maxAbs = 0, refMaxAbs = 0;
  unsigned long long nonFinite = 0, count = 0, big = 0;
};
static std::vector<size_t> checkedRows(size_t rows, long k) {
  std::vector<size_t> r;
  if (k <= 0 || rows <= (size_t)k) {
    for (size_t i = 0; i < rows; ++i) r.push_back(i);
    return r;
  }
  r = {0, 1, rows - 2, rows - 1};
  for (long i = 1; i < k; ++i) r.push_back(std::min(rows - 1, rows * i / k + i % 7));
  std::sort(r.begin(), r.end());
  r.erase(std::unique(r.begin(), r.end()), r.end());
  return r;
}
struct RefSet {
  size_t count = 0;
  size_t* dPairs = nullptr;
  double* dRef = nullptr;
};
static RefSet reference(const Problem& p, const GridOutArgs& a, long k) {
  RefSet r;
  const std::vector<size_t> rows = checkedRows(a.rows, k);
  std::vector<size_t> pairs(rows.size());
  for (size_t i = 0; i < rows.size(); ++i) pairs[i] = gridOutPair(a.q0, rows[i], a.n, a.tr);
  r.count = rows.size();
  size_t* dRows;
  HK(hipMalloc(&dRows, r.count * sizeof(size_t)));
  HK(hipMalloc(&r.dPairs, r.count * sizeof(size_t)));
  HK(hipMalloc(&r.dRef, r.count * C * sizeof(double)));
  HK(hipMemcpy(dRows, rows.data(), r.count * sizeof(size_t), hipMemcpyHostToDevice));
  HK(hipMemcpy(r.dPairs, pairs.data(), r.count * sizeof(size_t), hipMemcpyHostToDevice));
  for (size_t at = 0; at < r.count; at += 1u << 20) {
    const unsigned blocks = (unsigned)std::min<size_t>(1u << 20, r.count - at);
    gridOutReferenceK<<<blocks, C>>>(a.gathered, a.wout, a.ob, dRows + at, r.dRef + at * C);
    HK(hipGetLastError());
  }
  HK(hipDeviceSynchronize());
  HK(hipFree(dRows));
  return r;
}
static ErrStats compareTo(const RefSet& r, const void* out, const Problem& p) {
  TensorStats* d;
  HK(hipMalloc(&d, sizeof(TensorStats)));
  HK(hipMemset(d, 0, sizeof(TensorStats)));
  outCompareK<<<4096, 256>>>(out, p.xIn, p.args.pairBf16, r.dRef, r.dPairs, r.count, 0, 0, d);
  HK(hipGetLastError());
  TensorStats h;
  HK(hipMemcpy(&h, d, sizeof h, hipMemcpyDeviceToHost));
  outCompareK<<<4096, 256>>>(out, p.xIn, p.args.pairBf16, r.dRef, r.dPairs, r.count, 1, TOL_MAX_REL * h.refMaxAbs, d);
  HK(hipGetLastError());
  HK(hipMemcpy(&h, d, sizeof h, hipMemcpyDeviceToHost));
  HK(hipFree(d));
  ErrStats e;
  e.relRms = h.sr > 0 ? std::sqrt(h.se / h.sr) : (h.se > 0 ? INFINITY : 0);
  e.floorRelRms = h.sr > 0 ? std::sqrt(h.sf / h.sr) : 0;
  e.maxAbs = h.maxAbs; e.refMaxAbs = h.refMaxAbs; e.nonFinite = h.nonFinite; e.count = h.count; e.big = h.big;
  return e;
}

struct CheckResult {
  size_t checked = 0;
  ErrStats base, mine;
  PairStats vsBase{}, repeat{};
  unsigned long long outside = 0;
  double bar = 0, vsBaseBar = 0, vsBaseRelRms = 0;
  bool deterministic = false, ok = false;
};
static CheckResult check(const Options& o, Problem& p, const Impl& impl, int r0) {
  CheckResult c;
  launch(o.noBaseline ? impl : impls().at("baseline").first, p, r0, p.outBase);
  launch(impl, p, r0, p.outImpl);
  launch(impl, p, r0, p.outImpl2);
  HK(hipDeviceSynchronize());
  const GridOutArgs a = callAt(p, r0, p.outImpl);
  c.repeat = pairStats(p.outImpl2, p.outImpl, p);
  c.deterministic = c.repeat.bitsDiffer == 0;
  c.vsBase = pairStats(p.outImpl, p.outBase, p);
  c.vsBaseRelRms = c.vsBase.sb > 0 ? std::sqrt(c.vsBase.se / c.vsBase.sb) : (c.vsBase.se > 0 ? INFINITY : 0);
  c.outside = outsideTouched(p.outImpl, p, a);
  RefSet r = reference(p, a, o.checkRows);
  c.checked = r.count;
  c.base = compareTo(r, p.outBase, p);
  c.mine = compareTo(r, p.outImpl, p);
  HK(hipFree(r.dPairs)); HK(hipFree(r.dRef));
  c.bar = std::max((p.real ? TOL_VS_BASELINE_ERR : TOL_VS_BASELINE_ERR_GEN) * c.base.relRms, TOL_FLOOR_MULT * c.mine.floorRelRms);
  c.vsBaseBar = std::max(TOL_VS_BASELINE_REL_RMS, 2 * TOL_FLOOR_MULT * c.mine.floorRelRms);
  c.ok = c.deterministic && c.mine.nonFinite == 0 && c.vsBase.nonFinite == 0 && c.vsBase.touched == 0 && c.outside == 0 &&
         c.mine.big <= c.base.big && c.mine.relRms <= c.bar && c.vsBaseRelRms <= c.vsBaseBar;
  return c;
}
static void printCheck(const Options& o, const Problem& p, const CheckResult& c, const char* what, int r0) {
  const auto& a = p.args;
  const GridOutArgs call = callAt(p, r0, p.outImpl);
  printf("correctness, %s: q0 %zu rows %zu, %zu checked rows; n %d tr %d ob %s pair %s; inputs %s\n", what, call.q0,
         call.rows, c.checked, a.n, a.tr, a.ob ? "yes" : "no", a.pairBf16 ? "bf16" : "f32",
         o.inputs.empty() ? "generated" : o.inputs.c_str());
  if (o.noBaseline) printf("  (--no-baseline: the \"baseline\" lines below are the implementation itself)\n");
  printf("  update vs fp64: storage floor relRMS %.3e | baseline relRMS %.3e maxAbs/max|u| %.3e big %llu | %s relRMS %.3e "
         "maxAbs/max|u| %.3e big %llu non-finite %llu\n", c.mine.floorRelRms, c.base.relRms,
         c.base.refMaxAbs > 0 ? c.base.maxAbs / c.base.refMaxAbs : 0.0, c.base.big, o.impl.c_str(), c.mine.relRms,
         c.mine.refMaxAbs > 0 ? c.mine.maxAbs / c.mine.refMaxAbs : 0.0, c.mine.big, c.mine.nonFinite);
  printf("  %s vs baseline, all pairs: update relRMS %.3e (bar %.3e), %llu of %zu differ, non-finite %llu, slack written "
         "%llu, pairs outside the call written %llu; repeat run identical: %s\n", o.impl.c_str(), c.vsBaseRelRms,
         c.vsBaseBar, c.vsBase.bitsDiffer, p.count, c.vsBase.nonFinite, c.vsBase.touched, c.outside,
         c.deterministic ? "yes" : "NO");
  printf("CHECK %s (%s): update relRMS vs fp64 %.3e <= %.3e (max of %.2g x baseline %.3e, %.1f x floor %.3e); "
         "error / baseline error %.6f\n", c.ok ? "PASS" : "FAIL", what, c.mine.relRms, c.bar,
         p.real ? TOL_VS_BASELINE_ERR : TOL_VS_BASELINE_ERR_GEN, c.base.relRms, TOL_FLOOR_MULT, c.mine.floorRelRms,
         c.base.relRms > 0 ? c.mine.relRms / c.base.relRms : 0.0);
}
// the first call and, where there is one, the last (a partial chunk, the gathered buffer's rows past it NaN and Inf)
static bool checkAll(const Options& o, Problem& p, bool print) {
  const Impl& impl = impls().at(o.impl).first;
  const CheckResult first = check(o, p, impl, 0);
  if (print) printCheck(o, p, first, "first call", 0);
  bool ok = first.ok;
  if (p.chunk < p.args.n) {
    const int last = (p.args.n - 1) / p.chunk * p.chunk;
    const size_t lastRows = callAt(p, last, p.outImpl).rows;
    fillGatheredK<<<1024, 256>>>(p.gathered + lastRows * C, 0, p.gatheredRows + GATHERED_SLACK_ROWS - lastRows, 0.f, 0);
    HK(hipGetLastError());
    const CheckResult c = check(o, p, impl, last);
    if (print) printCheck(o, p, c, "last chunk", last);
    ok = ok && c.ok;
  }
  return ok;
}

static int sweep(Options o) {
  const int ns[] = {1, 2, 3, 5, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 100, 127, 129, 200, 257};
  struct Form { bool tr, ob; int chunk; float scale; };
  const Form forms[] = {{false, false, 0, 1.f}, {true, false, 0, 1.f}, {false, true, 3, 1.f}, {true, true, 7, 30.f}};
  int failed = 0, total = 0;
  printf("SWEEP %s: n x call form x pair type, every row checked\n", o.impl.c_str());
  o.checkRows = 0;
  for (const char* pair : {"bf16", "f32"})
    for (int n : ns)
      for (const Form& f : forms) {
        o.n = n; o.tr = f.tr; o.ob = f.ob; o.chunk = f.chunk; o.scale = f.scale; o.pair = pair; ++o.seed;
        Problem p = makeProblem(o);
        const bool ok = checkAll(o, p, false);
        failed += !ok; ++total;
        printf("%s %-4s n %4d tr %d ob %d chunk %3d scale %g\n", ok ? "ok  " : "FAIL", pair, n, f.tr, f.ob, p.chunk, f.scale);
        if (!ok) checkAll(o, p, true);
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
// a direction's calls, every chunk, timed as one span after the copy that restores the pair
static void timeOnce(const Impl& f, const Problem& p, void* out, int warmup, int iters, Timing& t) {
  auto direction = [&] { for (int r0 = 0; r0 < p.args.n; r0 += p.chunk) f(callAt(p, r0, out)); };
  for (int i = 0; i < warmup; ++i) direction();
  std::vector<hipEvent_t> ev(2 * iters);
  for (auto& e : ev) HK(hipEventCreate(&e));
  for (int i = 0; i < iters; ++i) {
    HK(hipMemcpyAsync(out, p.xIn, p.bytes, hipMemcpyDeviceToDevice, STREAM));
    HK(hipEventRecord(ev[2 * i], STREAM));
    direction();
    HK(hipEventRecord(ev[2 * i + 1], STREAM));
  }
  HK(hipEventSynchronize(ev.back()));
  for (int i = 0; i < iters; ++i) { float ms; HK(hipEventElapsedTime(&ms, ev[2 * i], ev[2 * i + 1])); t.ms.push_back(ms); }
  for (auto& e : ev) HK(hipEventDestroy(e));
}
static void report(const char* name, const Timing& t, const Problem& p) {
  const auto& a = p.args;
  const double pairs = (double)a.n * a.n, calls = (a.n + p.chunk - 1) / p.chunk, flop = 2.0 * C * C * pairs;
  const double bytes = pairs * C * 2 + 2 * pairs * C * (a.pairBf16 ? 2 : 4);
  const double med = pct(t.ms, 0.5), tflops = flop / (med * 1e-3) / 1e12;
  printf("TIME %-10s n %d (%.0f calls, chunk %d): median %.3f ms (p10 %.3f, p90 %.3f, min %.3f; %zu directions)  %.1f "
         "TFLOP/s = %.2f%% of %.0f  %.0f GB/s\n", name, a.n, calls, p.chunk, med, pct(t.ms, 0.1), pct(t.ms, 0.9),
         pct(t.ms, 0.0), t.ms.size(), tflops, 100 * tflops / PEAK_F16_TFLOPS, PEAK_F16_TFLOPS, bytes / (med * 1e-3) / 1e9);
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
  Problem p = makeProblem(o);
  if (!checkAll(o, p, true)) {
    printf("not timed: the correctness check failed\n");
    return 2;
  }
  if (o.time) timeAll(o, p);
  return 0;
}

// the candidate, in this translation unit (build.sh)
#include GRIDOUT_CANDIDATE_SOURCE
