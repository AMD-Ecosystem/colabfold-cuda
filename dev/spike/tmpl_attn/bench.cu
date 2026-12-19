// Template attention harness: cf-af3's template stack grid attention launch (the baseline) and a candidate behind one
// interface
// (tmpl_attn.h), checked against an fp64 reference before anything is timed. README.md has the usage.
#include "../../../af3/src/flash.cuh"
#include "tmpl_attn.h"
#include "reference.cuh"
#include <algorithm>
#include <cstring>
#include <functional>
#include <map>
#include TMPL_ATTN_CANDIDATE_SOURCE

// The correctness bar (README.md, "Correctness"), fixed before any candidate ran: against the fp64 reference on the checked rows, relative RMS error, max abs
// error over max |ref|, and relative RMS error no more than the baseline's on the same inputs (real activations), or
// TOL_VS_BASELINE_ERR_GENERATED times it (generated inputs: two kernels with the same arithmetic land within a few
// percent of each other there, either way); and the whole output against the baseline's.
constexpr double TOL_REL_RMS = 4e-3;
constexpr double TOL_MAX_REL = 2e-2;
constexpr double TOL_VS_BASELINE_ERR = 1.0;
constexpr double TOL_VS_BASELINE_ERR_GENERATED = 1.05;
constexpr double TOL_VS_BASELINE_REL_RMS = 2 * TOL_REL_RMS;
constexpr double TOL_FLOOR_MULT = 3;          // the baseline rule never asks for less than 3x the f16 floor
constexpr double TOL_ORACLE_KNOWN = 1e-12;    // the fp64 reference against a known-answer case's exact result
constexpr double PEAK_F16_TFLOPS = 2500.0;   // MI355X dense FP16 matrix, spec sheet

using Impl = std::function<void(const TmplAttnArgs&)>;

// exactly cf-af3's call (pairtrack.cuh, gridAttention's generic path: no mask when every token is real, no query bias;
// r0 and tr are read only with a mask); on HIP this dispatches to flashGridHalf<16, 4, false, 64, register-staged>, or
// to flashSplitHalf for one row of at most 192 tokens
static void runBaseline(const TmplAttnArgs& a) {
  flashGrid<half>(a.qkvg, a.bias, a.biasStride, nullptr, a.out, a.n, a.heads, TMPL_HEAD_DIM, 0, a.rows, false, a.scale);
}
static const std::map<std::string, std::pair<Impl, const char*>>& impls() {
  static const std::map<std::string, std::pair<Impl, const char*>> m = {
    {"baseline", {runBaseline, "flashGrid<half> D 16 (cf-af3 on HIP)"}},
    {"candidate", {tmplAttnCandidate, tmplAttnCandidateName()}},
  };
  return m;
}

struct Options {
  int n = 1208, heads = 4, warmup = 3, iters = 10, repeats = 3, checkRows = 8;
  long rows = -1;              // -1: cf-af3's chunk for n
  std::string impl = "baseline", inputs, scales = "typical", inputCase = "random";
  uint64_t seed = 1;
  bool time = true, sweep = false, padtest = false, forceTime = false;
};
static void usage() {
  fprintf(stderr,
          "bench --n=N [--rows=R] [--heads=H] [--impl=baseline|candidate] [--scales=typical|wide] [--inputs=DUMP_DIR]\n"
          "      [--case=random|uniform|onekey] [--seed=S] [--check-rows=K] [--warmup=W] [--iters=I] [--repeats=P] [--no-time]\n"
          "bench --sweep [--impl=...]     correctness only, over awkward sizes and every input case\n"
          "bench --padtest [--impl=...]   NaN, Inf and 65504 in the bias padding and the qkvg slack\n");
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
    else if (const char* v = val("--heads")) o.heads = atoi(v);
    else if (const char* v = val("--impl")) o.impl = v;
    else if (const char* v = val("--scales")) o.scales = v;
    else if (const char* v = val("--inputs")) o.inputs = v;
    else if (const char* v = val("--seed")) o.seed = strtoull(v, nullptr, 10);
    else if (const char* v = val("--warmup")) o.warmup = atoi(v);
    else if (const char* v = val("--iters")) o.iters = atoi(v);
    else if (const char* v = val("--repeats")) o.repeats = atoi(v);
    else if (const char* v = val("--case")) o.inputCase = v;
    else if (!strcmp(s, "--no-time")) o.time = false;
    else if (!strcmp(s, "--sweep")) o.sweep = true;
    else if (!strcmp(s, "--padtest")) o.padtest = true;
    else if (const char* v = val("--check-rows")) o.checkRows = atoi(v);
    else if (!strcmp(s, "--force-time")) o.forceTime = true;   // (timing ablations: time even if the check failed)
    else { fprintf(stderr, "unknown argument %s\n", s); usage(); }
  }
  if (!impls().count(o.impl)) { fprintf(stderr, "unknown --impl=%s\n", o.impl.c_str()); usage(); }
  if (o.scales != "typical" && o.scales != "wide") { fprintf(stderr, "unknown --scales=%s\n", o.scales.c_str()); usage(); }
  if (o.inputCase != "random" && o.inputCase != "uniform" && o.inputCase != "onekey") {
    fprintf(stderr, "unknown --case=%s\n", o.inputCase.c_str()); usage();
  }
  if (o.inputCase != "random" && !o.inputs.empty()) { fprintf(stderr, "--case applies to generated inputs only\n"); usage(); }
  if (o.n < 1 || o.rows == 0 || o.rows < -1 || o.heads < 1 || o.checkRows < 1) { fprintf(stderr, "n, rows, heads and check rows must be positive\n"); usage(); }
  return o;
}
// cf-af3's bias row stride (pairtrack.cuh): n rounded up to a multiple of 8
static int cfStride(int n) { return (n + 7) / 8 * 8; }
// cf-af3's rows a launch with memory to spare (pairtrack.cuh: max(256, 2^19 / n), at most n): 434 at 1208, 256 at 4967
static size_t cfRows(int n) { return std::min<size_t>(n, std::max<size_t>(256, ((size_t)1 << 19) / n)); }
static InputScales scalesFor(const std::string& name) {
  // typical: scores (scale q.k + bias, natural log) of standard deviation about 1.0 + 1.4; wide: about 9 + 5.5, a
  // softmax dominated by a few keys
  if (name == "wide") return {3.f, 3.f, 1.f, 3.f, 8.f};
  return {1.f, 1.f, 1.f, 2.f, 2.f};
}

struct Problem {
  TmplAttnArgs args{};
  __half *qkvg = nullptr, *bias = nullptr, *outBase = nullptr, *outImpl = nullptr;
  size_t qkvgCount = 0, outCount = 0, biasCount = 0;
};
static Problem makeProblem(const Options& o) {
  Problem p;
  Dump dump;
  int n = o.n, heads = o.heads;
  if (!o.inputs.empty()) { dump = readDump(o.inputs); n = dump.n; heads = dump.heads; }
  const size_t rows = o.rows > 0 ? (size_t)o.rows : !o.inputs.empty() ? dump.rows : cfRows(n);
  if (!o.inputs.empty() && rows > dump.rows) { fprintf(stderr, "the dump has %zu rows, %zu asked\n", dump.rows, rows); exit(1); }
  const int W = heads * TMPL_HEAD_DIM, stride = cfStride(n);
  if (!o.inputs.empty() && dump.biasStride != stride) { fprintf(stderr, "dump bias stride %d, expected %d\n", dump.biasStride, stride); exit(1); }
  p.qkvgCount = (rows * n + TMPL_QUERY_PAD) * 4 * W; p.outCount = rows * n * W; p.biasCount = (size_t)heads * n * stride;
  HK(hipMalloc(&p.qkvg, p.qkvgCount * 2)); HK(hipMalloc(&p.bias, p.biasCount * 2));
  HK(hipMalloc(&p.outBase, p.outCount * 2)); HK(hipMalloc(&p.outImpl, p.outCount * 2));
  HK(hipMemset(p.qkvg, 0, p.qkvgCount * 2));
  if (!o.inputs.empty()) {
    HK(hipMemcpy(p.qkvg, dump.qkvg.data(), rows * n * 4 * W * 2, hipMemcpyHostToDevice));
    HK(hipMemcpy(p.bias, dump.bias.data(), p.biasCount * 2, hipMemcpyHostToDevice));
  } else {
    const InputScales s = scalesFor(o.scales);
    fillQkvgK<<<4096, 256>>>(p.qkvg, rows * n * 4 * W, W, s, o.seed);
    fillBiasK<<<4096, 256>>>(p.bias, p.biasCount, n, stride, s.bias, o.seed * 7919 + 1);
    if (o.inputCase == "uniform") zeroQK<<<4096, 256>>>(p.qkvg, rows * n, W);
    if (o.inputCase != "random") fillBiasConstK<<<4096, 256>>>(p.bias, p.biasCount, n, stride, o.inputCase == "onekey");
    HK(hipGetLastError());
  }
  HK(hipDeviceSynchronize());
  p.args = {p.qkvg, p.bias, stride, nullptr, n, heads, rows, 1.f / sqrtf((float)TMPL_HEAD_DIM), STREAM};
  return p;
}
static void freeProblem(Problem& p) {
  for (__half* b : {p.qkvg, p.bias, p.outBase, p.outImpl}) HK(hipFree(b));
  p = Problem{};
}
static void launch(const Impl& f, TmplAttnArgs a, __half* out) {
  a.out = out;
  f(a);
  HK(hipGetLastError());
}
template <class T>
static std::vector<T> fetch(const T* d, size_t count) {
  std::vector<T> h(count);
  HK(hipMemcpy(h.data(), d, count * sizeof(T), hipMemcpyDeviceToHost));
  return h;
}
// the checked rows: the first, second and last, and evenly spaced ones (every row if there are at most K)
static std::vector<int> checkedRows(size_t rows, int k) {
  std::vector<int> r;
  if (rows <= (size_t)k) {
    for (size_t i = 0; i < rows; ++i) r.push_back((int)i);
    return r;
  }
  r = {0, 1, (int)rows - 1};
  for (int i = 1; i + 1 < k - 1; ++i) r.push_back((int)(rows * i / (k - 2)));
  std::sort(r.begin(), r.end());
  r.erase(std::unique(r.begin(), r.end()), r.end());
  return r;
}
static std::vector<__half> gatherRows(const std::vector<__half>& x, const std::vector<int>& rows, size_t perRow) {
  std::vector<__half> g;
  for (int r : rows) g.insert(g.end(), x.begin() + (size_t)r * perRow, x.begin() + (size_t)(r + 1) * perRow);
  return g;
}
// the fp64 reference at the checked rows: [rows.size()][n][W]
static std::vector<double> reference(const Problem& p, const std::vector<int>& rows) {
  const TmplAttnArgs& a = p.args;
  const size_t count = rows.size() * a.n * (size_t)a.heads * TMPL_HEAD_DIM;
  int* dRows; double* dRef;
  HK(hipMalloc(&dRows, rows.size() * sizeof(int))); HK(hipMalloc(&dRef, count * sizeof(double)));
  HK(hipMemcpy(dRows, rows.data(), rows.size() * sizeof(int), hipMemcpyHostToDevice));
  refTmplAttnK<<<dim3(a.n, a.heads, rows.size()), REF_THREADS>>>(a.qkvg, a.bias, a.biasStride, a.n, a.heads, (double)a.scale,
                                                                 dRows, dRef);
  HK(hipGetLastError());
  std::vector<double> ref(count);
  HK(hipMemcpy(ref.data(), dRef, count * sizeof(double), hipMemcpyDeviceToHost));
  HK(hipFree(dRows)); HK(hipFree(dRef));
  return ref;
}
static void printErr(const char* what, const ErrStats& s) {
  printf("  %-26s relRMS %.3e  maxAbs %.3e  maxAbs/max|ref| %.3e  cosine %.9f  non-finite %zu of %zu\n", what, s.relRms,
         s.maxAbs, s.maxAbs / s.refMaxAbs, s.cosine, s.nonFinite, s.count);
}
static bool passes(const ErrStats& s) {
  return s.nonFinite == 0 && s.relRms <= TOL_REL_RMS && s.maxAbs <= TOL_MAX_REL * s.refMaxAbs;
}
struct CheckResult {
  std::vector<int> rows;
  ErrStats floor, baseRef, vsRef, vsBase;
  double oracleVsKnown = 0;     // max |oracle - exact| / max |exact| for the uniform and onekey cases
  double relBar = 0;            // the relRMS this implementation had to meet
  double vsBaseFactor = 0;      // ...at most this times the baseline's (above the floor)
  bool deterministic = false, ok = false;
};
// the reference against the exact answer of a known-answer case: max |difference| / max |exact|
static double oracleVsKnown(const Options& o, const Problem& p, const std::vector<int>& rows, const std::vector<double>& ref) {
  if (o.inputCase == "random") return 0;
  const size_t perRow = (size_t)p.args.n * 4 * p.args.heads * TMPL_HEAD_DIM;
  const std::vector<__half> x = gatherRows(fetch(p.qkvg, p.args.rows * perRow), rows, perRow);
  const std::vector<double> exact = knownAnswer(o.inputCase == "onekey", x, rows.size(), p.args.n, p.args.heads);
  double d = 0, m = 0;
  for (size_t i = 0; i < exact.size(); ++i) { d = std::max(d, std::fabs(ref[i] - exact[i])); m = std::max(m, std::fabs(exact[i])); }
  return d / m;
}
// Correctness first: the implementation against fp64 on the checked rows, and against the baseline everywhere
static CheckResult check(const Options& o, Problem& p, const Impl& impl) {
  CheckResult c;
  launch(impls().at("baseline").first, p.args, p.outBase);
  HK(hipMemset(p.outImpl, 0xff, p.outCount * 2));   // (NaN: an output the implementation never writes shows)
  launch(impl, p.args, p.outImpl);
  HK(hipDeviceSynchronize());
  const std::vector<__half> base = fetch(p.outBase, p.outCount), mine = fetch(p.outImpl, p.outCount);
  launch(impl, p.args, p.outImpl);
  HK(hipDeviceSynchronize());
  const std::vector<__half> again = fetch(p.outImpl, p.outCount);
  c.deterministic = !memcmp(again.data(), mine.data(), mine.size() * 2);
  const size_t perRow = (size_t)p.args.n * p.args.heads * TMPL_HEAD_DIM;
  c.rows = checkedRows(p.args.rows, o.checkRows);
  const std::vector<double> ref = reference(p, c.rows);
  c.oracleVsKnown = oracleVsKnown(o, p, c.rows, ref);
  c.floor = f16Floor(ref);
  c.baseRef = compareToRef(gatherRows(base, c.rows, perRow), ref);
  c.vsRef = compareToRef(gatherRows(mine, c.rows, perRow), ref);
  c.vsBase = compareWhole(mine, base);
  // no worse than the baseline, where that is above 3x the storage floor (small sizes and the known-answer cases put
  // the baseline itself near the floor)
  c.vsBaseFactor = o.inputs.empty() ? TOL_VS_BASELINE_ERR_GENERATED : TOL_VS_BASELINE_ERR;
  c.relBar = std::min(TOL_REL_RMS, std::max(c.vsBaseFactor * c.baseRef.relRms, TOL_FLOOR_MULT * c.floor.relRms));
  c.ok = passes(c.vsRef) && c.vsRef.relRms <= c.relBar && c.vsBase.nonFinite == 0 &&
         c.vsBase.relRms <= TOL_VS_BASELINE_REL_RMS && c.oracleVsKnown <= TOL_ORACLE_KNOWN && c.deterministic;
  return c;
}
static void printCheck(const Options& o, const Problem& p, const CheckResult& c) {
  printf("correctness: %zu checked rows (", c.rows.size());
  for (int r : c.rows) printf(" %d", r);
  printf(" ) of %zu, every query and head; inputs %s\n", p.args.rows, o.inputCase.c_str());
  if (o.inputCase != "random") printf("  fp64 reference vs the exact answer: max diff / max %.3e\n", c.oracleVsKnown);
  printErr("f16 storage floor", c.floor);
  printErr("baseline vs fp64", c.baseRef);
  printErr((o.impl + " vs fp64").c_str(), c.vsRef);
  printErr((o.impl + " vs baseline").c_str(), c.vsBase);
  printf("  %s repeat run identical: %s\n", o.impl.c_str(), c.deterministic ? "yes" : "NO");
  printf("CHECK %s: vs fp64 relRMS <= %.3e (min of %.1e and max(%.3g x baseline %.3e, %.0f x floor)), maxAbs/max|ref| <= "
         "%.1e; vs baseline relRMS <= %.1e; deterministic; headroom %.2fx on relRMS\n", c.ok ? "PASS" : "FAIL", c.relBar,
         TOL_REL_RMS, c.vsBaseFactor, c.baseRef.relRms, TOL_FLOOR_MULT, TOL_MAX_REL, TOL_VS_BASELINE_REL_RMS,
         c.relBar / c.vsRef.relRms);
}
// correctness only, over sizes that are not multiples of any tile (and a few that are) and every input case
static int sweep(Options o) {
  const int ns[] = {1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 97, 127, 128, 129, 191, 192, 193, 255, 257,
                    1000, 1025, 1699, 1700, 1701};
  const long rowsList[] = {1, 2, 5, 64};
  const char* cases[][2] = {{"random", "typical"}, {"random", "wide"}, {"uniform", "typical"}, {"onekey", "typical"}};
  int failed = 0, total = 0;
  printf("SWEEP %s: n x rows x case, every row checked (at most 8)\n", o.impl.c_str());
  for (int n : ns)
    for (long rows : rowsList)
      for (auto& kase : cases) {
        o.n = n; o.rows = rows; o.inputCase = kase[0]; o.scales = kase[1];
        Problem p = makeProblem(o);
        const CheckResult c = check(o, p, impls().at(o.impl).first);
        failed += !c.ok; ++total;
        printf("%s n %5d rows %zu %-7s %-7s: relRMS %.3e (bar %.3e) baseline %.3e  maxAbs/max|ref| %.3e  vs baseline "
               "%.3e  oracle-vs-exact %.1e  %s\n", c.ok ? "ok  " : "FAIL", n, p.args.rows, kase[0], kase[1], c.vsRef.relRms,
               c.relBar, c.baseRef.relRms, c.vsRef.maxAbs / c.vsRef.refMaxAbs, c.vsBase.relRms, c.oracleVsKnown,
               c.deterministic ? "" : "NONDETERMINISTIC");
        freeProblem(p);
      }
  printf("SWEEP %s: %d of %d failed\n", failed ? "FAIL" : "PASS", failed, total);
  return failed ? 2 : 0;
}

// The padding check: the bias columns n..biasStride-1 and the qkvg slack past the last row are not inputs. With the
// same live inputs and those set to NaN, +Inf, -Inf and 65504, every output must be finite and bitwise identical to
// the run with zeros there.
static int padtest(Options o) {
  const struct { int n; long rows; } sizes[] = {{1, 1}, {2, 2}, {15, 3}, {17, 2}, {33, 5}, {47, 1}, {49, 2}, {63, 1},
                                                {65, 2}, {97, 5}, {100, 3}, {129, 2}, {193, 5}, {1001, 2}, {1207, 5},
                                                {1701, 2}};
  const struct { const char* name; uint16_t bits; } pads[] = {
    {"nan", 0x7e00}, {"+inf", 0x7c00}, {"-inf", 0xfc00}, {"65504", 0x7bff}};
  const Impl& impl = impls().at(o.impl).first;
  int failures = 0;
  auto finite = [](uint16_t b) { return (b & 0x7c00) != 0x7c00; };
  for (const auto& sz : sizes) {
    o.n = sz.n; o.rows = sz.rows; o.inputCase = "random"; o.scales = "typical";
    Problem p = makeProblem(o);
    const int n = p.args.n, stride = p.args.biasStride, W = p.args.heads * TMPL_HEAD_DIM;
    const size_t live = p.args.rows * n * 4 * (size_t)W;
    const std::vector<uint16_t> bias0 = fetch(reinterpret_cast<uint16_t*>(p.bias), p.biasCount);
    auto run = [&](uint16_t pad, bool poison, std::vector<uint16_t>& out) {
      std::vector<uint16_t> b = bias0, slack(p.qkvgCount - live, poison ? pad : 0);
      if (poison)
        for (size_t r = 0; r < (size_t)p.args.heads * n; ++r)
          for (int j = n; j < stride; ++j) b[r * stride + j] = pad;
      HK(hipMemcpy(p.bias, b.data(), b.size() * 2, hipMemcpyHostToDevice));
      HK(hipMemcpy(p.qkvg + live, slack.data(), slack.size() * 2, hipMemcpyHostToDevice));
      HK(hipMemset(p.outImpl, 0xff, p.outCount * 2));
      launch(impl, p.args, p.outImpl);
      HK(hipDeviceSynchronize());
      out = fetch(reinterpret_cast<uint16_t*>(p.outImpl), p.outCount);
    };
    std::vector<uint16_t> ref, got;
    run(0, false, ref);
    size_t refBad = 0;
    for (uint16_t v : ref) refBad += !finite(v);
    failures += refBad != 0;
    printf("n %5d rows %zu stride %5d  zero padding: %zu non-finite of %zu\n", n, p.args.rows, stride, refBad, p.outCount);
    for (const auto& pd : pads) {
      run(pd.bits, true, got);
      size_t bad = 0, diff = 0;
      for (size_t i = 0; i < got.size(); ++i) { bad += !finite(got[i]); diff += got[i] != ref[i]; }
      const bool ok = bad == 0 && diff == 0;
      failures += !ok;
      printf("  padding %-6s %s: %zu non-finite, %zu differ from zero padding\n", pd.name, ok ? "ok  " : "FAIL", bad, diff);
    }
    freeProblem(p);
  }
  printf("PADTEST %s: %d failed (%s)\n", failures ? "FAIL" : "PASS", failures, impls().at(o.impl).second);
  return failures ? 2 : 0;
}

struct Timing { std::vector<float> ms; };
static float pct(std::vector<float> v, double q) {
  std::sort(v.begin(), v.end());
  return v[(size_t)std::min<double>(v.size() - 1, std::floor(q * (v.size() - 1) + 0.5))];
}
static void timeOnce(const Impl& f, const Problem& p, __half* out, int warmup, int iters, Timing& t) {
  for (int i = 0; i < warmup; ++i) launch(f, p.args, out);
  std::vector<hipEvent_t> ev(iters + 1);
  for (auto& e : ev) HK(hipEventCreate(&e));
  HK(hipEventRecord(ev[0], STREAM));
  for (int i = 0; i < iters; ++i) { launch(f, p.args, out); HK(hipEventRecord(ev[i + 1], STREAM)); }
  HK(hipEventSynchronize(ev[iters]));
  for (int i = 0; i < iters; ++i) { float ms; HK(hipEventElapsedTime(&ms, ev[i], ev[i + 1])); t.ms.push_back(ms); }
  for (auto& e : ev) HK(hipEventDestroy(e));
}
static void report(const char* name, const Timing& t, const TmplAttnArgs& a) {
  const double flop = 4.0 * TMPL_HEAD_DIM * a.heads * (double)a.rows * a.n * a.n, med = pct(t.ms, 0.5);
  const double tflops = flop / (med * 1e-3) / 1e12;
  printf("TIME %-10s n %d rows %zu: median %.4f ms (p10 %.4f, p90 %.4f, min %.4f; %zu launches)  %.1f TFLOP/s = %.2f%% of "
         "%.0f\n", name, a.n, a.rows, med, pct(t.ms, 0.1), pct(t.ms, 0.9), pct(t.ms, 0.0), t.ms.size(), tflops,
         100 * tflops / PEAK_F16_TFLOPS, PEAK_F16_TFLOPS);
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
  if (o.padtest) return padtest(o);
  Problem p = makeProblem(o);
  printf("n %d  rows %zu  heads %d  D %d  bias stride %d  inputs %s\n", p.args.n, p.args.rows, p.args.heads, TMPL_HEAD_DIM,
         p.args.biasStride, o.inputs.empty() ? (o.inputCase + " " + o.scales).c_str() : o.inputs.c_str());
  const CheckResult c = check(o, p, impls().at(o.impl).first);
  printCheck(o, p, c);
  if (!c.ok && !o.forceTime) {
    printf("not timed: the correctness check failed\n");
    return 2;
  }
  if (o.time) timeAll(o, p);
  return 0;
}
