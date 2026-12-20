// Pair-logit projection harness: cf-af3's lnHeadsK (the baseline) and a candidate behind one interface (ln_heads.h),
// checked against an fp64 reference before anything is timed. README.md has the usage.
#include "../../../af3/src/flash.cuh"
#include "../../../af3/src/fusedtriangle.cuh"
#include "reference.cuh"
#include "ln_heads.h"
#include <functional>
#include <map>

// The correctness bar (README.md, "Correctness"), over every output of the call against fp64: relative RMS error at most
// TOL_VS_BASELINE_ERR (real activations) or TOL_VS_BASELINE_ERR_GEN (generated inputs) times the baseline's, never asked
// to be below TOL_FLOOR; the largest error at most TOL_MAX_VS_BASELINE times the baseline's (or TOL_FLOOR of max |ref|);
// within TOL_VS_BASELINE_REL_RMS of the baseline; the second run bitwise identical; nothing past the output written;
// no non-finite value.
constexpr double TOL_VS_BASELINE_ERR = 1.0;
constexpr double TOL_VS_BASELINE_ERR_GEN = 1.05;
constexpr double TOL_MAX_VS_BASELINE = 1.5;
constexpr double TOL_FLOOR = 1e-5;
constexpr double TOL_VS_BASELINE_REL_RMS = 1e-2;
constexpr int C = LH_C, N = LH_N;
constexpr size_t SLACK_ROWS = 64;     // rows past the call's in x: NaN and Inf
constexpr size_t OUT_SLACK = 4096;    // floats past the output that must keep their contents
constexpr uint32_t SENTINEL = 0x7fc0beefu;

using Impl = std::function<bool(const LnHeadsArgs&)>;

// cf-af3's call (singleTrack -> lnHeads128<16> -> lnHeadsRaw)
static bool runBaseline(const LnHeadsArgs& a) {
  PAIR16 = a.pairBf16;
  lnHeadsRaw<N, C>(reinterpret_cast<const float*>(a.x), a.lnScale, a.lnOffset, reinterpret_cast<const half*>(a.w), a.out,
                   a.rows, nullptr, 0, 0, 0, false, 0, nullptr, a.rowBias);
  PAIR16 = false;
  return true;
}
static const std::map<std::string, std::pair<Impl, const char*>>& impls() {
  static const std::map<std::string, std::pair<Impl, const char*>> m = {
    {"baseline", {runBaseline, "lnHeadsRaw -> lnHeadsK (cf-af3 on HIP)"}},
    {"candidate", {lnHeadsCandidate, lnHeadsCandidateName()}},
  };
  return m;
}

struct Options {
  long n = 1208;                  // generated rows n * n, unless --rows
  long rows = 0;
  int warmup = 3, iters = 10, repeats = 3;
  std::string impl = "baseline", inputs, pair = "bf16", cs = "normal";
  float scale = 1.f;
  uint64_t seed = 1;
  bool rowBias = true, time = true, sweep = false;
};
static void usage() {
  fprintf(stderr,
          "bench [--n=N | --rows=R] [--impl=baseline|candidate] [--pair=bf16|f32] [--case=normal|wide|constant]\n"
          "      [--scale=S] [--row-bias=0|1] [--inputs=DUMP_DIR] [--seed=S] [--warmup=W] [--iters=I] [--repeats=P]\n"
          "      [--no-time]\n"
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
    if (const char* v = val("--n")) o.n = atol(v);
    else if (const char* v = val("--rows")) o.rows = atol(v);
    else if (const char* v = val("--impl")) o.impl = v;
    else if (const char* v = val("--pair")) o.pair = v;
    else if (const char* v = val("--case")) o.cs = v;
    else if (const char* v = val("--scale")) o.scale = (float)atof(v);
    else if (const char* v = val("--row-bias")) o.rowBias = atoi(v);
    else if (const char* v = val("--inputs")) o.inputs = v;
    else if (const char* v = val("--seed")) o.seed = strtoull(v, nullptr, 10);
    else if (const char* v = val("--warmup")) o.warmup = atoi(v);
    else if (const char* v = val("--iters")) o.iters = atoi(v);
    else if (const char* v = val("--repeats")) o.repeats = atoi(v);
    else if (!strcmp(s, "--no-time")) o.time = false;
    else if (!strcmp(s, "--sweep")) o.sweep = true;
    else usage();
  }
  if (!impls().count(o.impl) || (o.pair != "bf16" && o.pair != "f32") ||
      (o.cs != "normal" && o.cs != "wide" && o.cs != "constant"))
    usage();
  return o;
}

struct Problem {
  LnHeadsArgs args{};
  bool real = false;
  std::string label;
  void* x = nullptr;
  float *scale = nullptr, *offset = nullptr, *rowBias = nullptr, *outBase = nullptr, *outImpl = nullptr, *outImpl2 = nullptr;
  __half* w = nullptr;
  ~Problem() {
    for (void* p : {x, (void*)scale, (void*)offset, (void*)rowBias, (void*)outBase, (void*)outImpl, (void*)outImpl2, (void*)w})
      if (p) HK(hipFree(p));
  }
};
static Case caseOf(const std::string& s) { return s == "wide" ? Case::Wide : s == "constant" ? Case::Constant : Case::Normal; }
static float* allocOut(size_t rows) {
  float* p;
  HK(hipMalloc(&p, ((size_t)N * rows + OUT_SLACK) * 4));
  return p;
}
static void resetOut(float* p, size_t rows) { HK(hipMemsetD32Async((hipDeviceptr_t)p, SENTINEL, (size_t)N * rows + OUT_SLACK, STREAM)); }
// Each problem is a new job: an implementation may cache what it derives from the weights by their address (cf-af3's
// caches, forgotten at the start of every job), and a new problem's weights can reuse a freed one's address.
static void makeCommon(Problem& p, size_t rows, bool bf16) {
  for (auto& f : FORGET_HOOKS) f();
  const size_t es = bf16 ? 2 : 4;
  HK(hipMalloc(&p.x, (rows + SLACK_ROWS) * C * es));
  HK(hipMalloc(&p.scale, C * 4));
  HK(hipMalloc(&p.offset, C * 4));
  HK(hipMalloc(&p.w, C * N * 2));
  HK(hipMalloc(&p.rowBias, rows * 4 + 16));
  p.outBase = allocOut(rows); p.outImpl = allocOut(rows); p.outImpl2 = allocOut(rows);
  p.args = LnHeadsArgs{p.x, bf16, p.scale, p.offset, p.w, nullptr, nullptr, rows, C, N, STREAM};
}
static Problem* makeGenerated(size_t rows, bool bf16, Case cs, float scale, bool rowBias, uint64_t seed) {
  Problem* p = new Problem;
  makeCommon(*p, rows, bf16);
  fillRowsK<<<4096, 256, 0, STREAM>>>(p->x, bf16, rows, rows + SLACK_ROWS, cs, scale, seed);
  fillFloatK<<<1, 128, 0, STREAM>>>(p->scale, C, 1.f, 0.3f, seed ^ 1);
  fillFloatK<<<1, 128, 0, STREAM>>>(p->offset, C, 0.f, 0.1f, seed ^ 2);
  fillFloatK<<<4096, 256, 0, STREAM>>>(p->rowBias, rows, 0.f, 2.f, seed ^ 3);
  std::vector<__half> w(C * N);
  for (int i = 0; i < C * N; ++i) w[i] = __float2half(normalAt(seed ^ 4, i) / sqrtf((float)C));
  HK(hipMemcpy(p->w, w.data(), w.size() * 2, hipMemcpyHostToDevice));
  if (rowBias) p->args.rowBias = p->rowBias;
  char buf[160];
  snprintf(buf, sizeof buf, "generated rows %zu %s case %d scale %g rowBias %d", rows, bf16 ? "bf16" : "f32", (int)cs, scale, rowBias);
  p->label = buf;
  HK(hipStreamSynchronize(STREAM));
  return p;
}
static Problem* makeFromDump(const std::string& dir) {
  const LnHeadsDump d = readLnHeadsDump(dir);
  Problem* p = new Problem;
  makeCommon(*p, d.rows, d.bf16);
  p->real = true;
  const size_t es = d.bf16 ? 2 : 4;
  HK(hipMemcpy(p->x, d.x.data(), d.x.size(), hipMemcpyHostToDevice));
  fillRowsK<<<1, 256, 0, STREAM>>>((char*)p->x + d.rows * C * es, d.bf16, 0, SLACK_ROWS, Case::Normal, 1.f, 9);
  HK(hipMemcpy(p->scale, d.scale.data(), C * 4, hipMemcpyHostToDevice));
  HK(hipMemcpy(p->offset, d.offset.data(), C * 4, hipMemcpyHostToDevice));
  HK(hipMemcpy(p->w, d.w.data(), C * N * 2, hipMemcpyHostToDevice));
  if (d.hasRowBias) {
    HK(hipMemcpy(p->rowBias, d.rowBias.data(), d.rows * 4, hipMemcpyHostToDevice));
    p->args.rowBias = p->rowBias;
  }
  p->label = "dump " + dir + " rows " + std::to_string(d.rows) + " of " + std::to_string(d.callRows) + (d.bf16 ? " bf16" : " f32") +
             " rowBias " + std::to_string(d.hasRowBias);
  HK(hipStreamSynchronize(STREAM));
  return p;
}

static ErrStats compare(const Problem& p, const float* out, const float* other) {
  ErrStats* d;
  HK(hipMalloc(&d, sizeof(ErrStats)));
  HK(hipMemset(d, 0, sizeof(ErrStats)));
  compareK<<<(unsigned)std::min<size_t>((p.args.rows + 255) / 256, 8192), 256, 0, STREAM>>>(p.args, out, other, d);
  ErrStats h;
  HK(hipMemcpy(&h, d, sizeof h, hipMemcpyDeviceToHost));
  HK(hipFree(d));
  return h;
}
static size_t slackTouched(const float* out, size_t rows) {
  std::vector<uint32_t> h(OUT_SLACK);
  HK(hipMemcpy(h.data(), out + (size_t)N * rows, OUT_SLACK * 4, hipMemcpyDeviceToHost));
  return (size_t)std::count_if(h.begin(), h.end(), [](uint32_t v) { return v != SENTINEL; });
}
static double rel(double sq, double refSq) { return refSq > 0 ? sqrt(sq / refSq) : sqrt(sq); }
static void printStats(const char* name, const ErrStats& s) {
  printf("  %-9s relRMS %.4e (vs ln16 ref %.4e)  maxErr %.4e (ln16 %.4e) of max|ref| %.4e  nonfinite %llu\n", name,
         rel(s.errSq, s.refSq), rel(s.err16Sq, s.refSq), s.maxErr, s.maxErr16, s.maxRef, s.nonFinite);
}
static void runTo(const Impl& f, Problem& p, float* out, bool* declined = nullptr) {
  resetOut(out, p.args.rows);
  LnHeadsArgs a = p.args;
  a.out = out;
  const bool handled = f(a);
  HK(hipStreamSynchronize(STREAM));
  if (declined) *declined = !handled;
}
// The baseline, the implementation twice, and the bar. Returns true on pass (a declined call passes if allowed).
static bool check(Problem& p, const std::string& impl, bool verbose, bool allowDecline = false) {
  runTo(impls().at("baseline").first, p, p.outBase);
  const ErrStats b = compare(p, p.outBase, nullptr);
  if (impl == "baseline") {
    if (verbose) { printf("%s\n", p.label.c_str()); printStats("baseline", b); }
    return b.nonFinite == 0;
  }
  bool declined = false;
  runTo(impls().at(impl).first, p, p.outImpl, &declined);
  if (declined) {
    printf("%s %s: declined\n", allowDecline ? "OK  " : "FAIL", p.label.c_str());
    return allowDecline;
  }
  runTo(impls().at(impl).first, p, p.outImpl2);
  const ErrStats c = compare(p, p.outImpl, p.outBase), c2 = compare(p, p.outImpl, p.outImpl2);
  const double tol = p.real ? TOL_VS_BASELINE_ERR : TOL_VS_BASELINE_ERR_GEN;
  const double bErr = rel(b.errSq, b.refSq), cErr = rel(c.errSq, c.refSq);
  const size_t touched = slackTouched(p.outImpl, p.args.rows);
  std::string why;
  if (cErr > std::max(tol * bErr, TOL_FLOOR)) why += " relRMS";
  if (c.maxErr > std::max(TOL_MAX_VS_BASELINE * b.maxErr, TOL_FLOOR * c.maxRef)) why += " maxErr";
  if (rel(c.diffSq, c.refSq) > TOL_VS_BASELINE_REL_RMS) why += " vsBaseline";
  if (c2.diffBits) why += " nondeterministic(" + std::to_string(c2.diffBits) + ")";
  if (c.nonFinite) why += " nonfinite";
  if (touched) why += " slack(" + std::to_string(touched) + ")";
  const bool ok = why.empty();
  if (verbose || !ok) {
    const double b16 = rel(b.err16Sq, b.refSq), c16 = rel(c.err16Sq, c.refSq);
    printf("%s %s: cand/base relRMS %.7f (ln16 ref %.4f), maxErr %.4f, vs baseline relRMS %.3e max %.3e%s\n", ok ? "PASS" : "FAIL",
           p.label.c_str(), bErr > 0 ? cErr / bErr : 0.0, b16 > 0 ? c16 / b16 : 0.0, b.maxErr > 0 ? c.maxErr / b.maxErr : 0.0,
           rel(c.diffSq, c.refSq), c.maxDiff, why.empty() ? "" : (" <-" + why).c_str());
    if (verbose) { printStats("baseline", b); printStats(impl.c_str(), c); }
  }
  return ok;
}

static int sweep(const Options& o) {
  const std::vector<size_t> rowsList = {1, 2, 15, 16, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 513, 1000, 1023,
                                        4097, 65535, 65536, 65537, 300 * 300, 1208L * 1208 + 7};
  int fail = 0, total = 0;
  for (size_t rows : rowsList)
    for (bool bf16 : {true, false})
      for (Case cs : {Case::Normal, Case::Wide, Case::Constant})
        for (bool rb : {false, true}) {
          std::unique_ptr<Problem> p(makeGenerated(rows, bf16, cs, cs == Case::Wide ? 4.f : 1.f, rb, 7 + rows));
          ++total;
          fail += !check(*p, o.impl, false);
        }
  printf("SWEEP %s: %d of %d cases pass\n", o.impl.c_str(), total - fail, total);
  return fail ? 2 : 0;
}

struct Timing { std::vector<float> ms; };
static float pct(std::vector<float> v, double q) {
  std::sort(v.begin(), v.end());
  return v[(size_t)std::min<double>(v.size() - 1, std::floor(q * (v.size() - 1) + 0.5))];
}
static void timeOnce(const Impl& f, Problem& p, float* out, int warmup, int iters, Timing& t) {
  LnHeadsArgs a = p.args;
  a.out = out;
  for (int i = 0; i < warmup; ++i) f(a);
  std::vector<hipEvent_t> ev(2 * iters);
  for (auto& e : ev) HK(hipEventCreate(&e));
  for (int i = 0; i < iters; ++i) {
    HK(hipEventRecord(ev[2 * i], STREAM));
    f(a);
    HK(hipEventRecord(ev[2 * i + 1], STREAM));
  }
  HK(hipEventSynchronize(ev.back()));
  for (int i = 0; i < iters; ++i) { float ms; HK(hipEventElapsedTime(&ms, ev[2 * i], ev[2 * i + 1])); t.ms.push_back(ms); }
  for (auto& e : ev) HK(hipEventDestroy(e));
}
static void report(const char* name, const Timing& t, const Problem& p) {
  const auto& a = p.args;
  const double bytes = (double)a.rows * (C * (a.pairBf16 ? 2 : 4) + N * 4 + (a.rowBias ? 4 : 0));
  const double med = pct(t.ms, 0.5);
  printf("TIME %-10s rows %zu: median %.4f ms (p10 %.4f, p90 %.4f, min %.4f; %zu calls)  %.0f GB/s\n", name, a.rows, med,
         pct(t.ms, 0.1), pct(t.ms, 0.9), pct(t.ms, 0.0), t.ms.size(), bytes / (med * 1e-3) / 1e9);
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
  std::unique_ptr<Problem> p(o.inputs.empty()
                                 ? makeGenerated(o.rows ? (size_t)o.rows : (size_t)o.n * o.n, o.pair == "bf16", caseOf(o.cs),
                                                 o.scale, o.rowBias, o.seed)
                                 : makeFromDump(o.inputs));
  if (!check(*p, o.impl, true)) {
    printf("not timed: the correctness check failed\n");
    return 2;
  }
  if (o.time) timeAll(o, *p);
  return 0;
}

// the candidate, in this translation unit (build.sh)
#include LNHEADS_CANDIDATE_SOURCE
