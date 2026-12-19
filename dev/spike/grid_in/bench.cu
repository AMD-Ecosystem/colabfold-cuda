// Grid attention input-projection harness: cf-af3's gridInK (the baseline) and a candidate behind one interface
// (grid_in.h), checked against an fp64 reference before anything is timed. README.md has the usage.
#include "../../../af3/src/flash.cuh"
#include "../../../af3/src/fusedtriangle.cuh"
#include "reference.cuh"
#include "grid_in.h"
#include <functional>
#include <map>

// The correctness bar (README.md, "Correctness"), for out (q, k, v, gate) and the bias over the checked rows against
// fp64: relative RMS error at most TOL_VS_BASELINE_ERR (real activations) or TOL_VS_BASELINE_ERR_GEN (generated
// inputs) times the baseline's, never asked to be below TOL_FLOOR_MULT times the f16 storage floor; no more elements
// off by more than TOL_MAX_REL of max |ref| and one ulp than the baseline has (a call with one bias head and one token
// has a single bias element, so max |ref| is that element and its own rounding error can exceed the fraction); the
// whole outputs against the baseline within TOL_VS_BASELINE_REL_RMS; the second run bitwise identical; nothing
// written past the window's rows of out or in the bias's padding columns; no non-finite value.
constexpr double TOL_VS_BASELINE_ERR = 1.0;
constexpr double TOL_VS_BASELINE_ERR_GEN = 1.05;
constexpr double TOL_FLOOR_MULT = 1.5;
constexpr double TOL_MAX_REL = 2e-2;
constexpr double TOL_VS_BASELINE_REL_RMS = 1e-2;
constexpr double PEAK_F16_TFLOPS = 2500.0;   // MI355X dense FP16 matrix, spec sheet
constexpr int C = TRI_C;
constexpr size_t OUT_SLACK_ROWS = 128;       // cf-af3's qkvg buffer: the last query block's padding
constexpr uint16_t FILL = 0xffff;            // (a NaN) every output buffer's contents before a call
static const char* TENSOR[2] = {"out", "bias"};

using Impl = std::function<void(const GridInArgs&)>;

// cf-af3's call (gridIn128 -> gridInRaw on HIP: the B200 form and the wide and T4 forms are never taken there)
static void runBaseline(const GridInArgs& a) {
  PAIR16 = a.pairBf16;
  gridInRaw<128>(a.pair, a.lnScale, a.lnOffset, reinterpret_cast<const half*>(a.wq), a.qb ? a.qb - 3 * C : nullptr,
                 reinterpret_cast<half*>(a.out), a.n, a.q0, a.rows, a.tr, reinterpret_cast<const half*>(a.wb),
                 reinterpret_cast<half*>(a.bias), a.heads, a.stride, a.swap, nullptr, false, nullptr, a.wlo, a.whi);
}
static const std::map<std::string, std::pair<Impl, const char*>>& impls() {
  static const std::map<std::string, std::pair<Impl, const char*>> m = {
    {"baseline", {runBaseline, "gridInRaw -> gridInK (cf-af3 on HIP)"}},
    {"candidate", {gridInCandidate, gridInCandidateName()}},
  };
  return m;
}

struct Options {
  int n = 1208, heads = 4, chunk = 0, warmup = 2, iters = 5, repeats = 3;   // chunk 0: cf-af3's rows a chunk
  long checkRows = 1 << 16;
  std::string impl = "baseline", inputs, scales = "typical", pair;
  uint64_t seed = 1;
  bool tr = false, swap = false, qb = true, time = true, sweep = false, noBaseline = false, refLn16 = false;
};
static void usage() {
  fprintf(stderr,
          "bench [--n=N] [--impl=baseline|candidate] [--pair=bf16|f32] [--scales=typical|wide] [--heads=H] [--tr=0|1]\n"
          "      [--swap=0|1] [--qb=0|1] [--chunk=TOKENS] [--inputs=DUMP_DIR] [--seed=S] [--check-rows=K (0: all)]\n"
          "      [--warmup=W] [--iters=I] [--repeats=P] [--no-time] [--no-baseline]\n"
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
    else if (const char* v = val("--scales")) o.scales = v;
    else if (const char* v = val("--heads")) o.heads = atoi(v);
    else if (const char* v = val("--tr")) o.tr = atoi(v);
    else if (const char* v = val("--swap")) o.swap = atoi(v);
    else if (const char* v = val("--qb")) o.qb = atoi(v);
    else if (const char* v = val("--chunk")) o.chunk = atoi(v);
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
    else { fprintf(stderr, "unknown argument %s\n", s); usage(); }
  }
  if (!impls().count(o.impl)) { fprintf(stderr, "unknown --impl=%s\n", o.impl.c_str()); usage(); }
  if (o.scales != "typical" && o.scales != "wide") { fprintf(stderr, "unknown --scales=%s\n", o.scales.c_str()); usage(); }
  if (!o.pair.empty() && o.pair != "bf16" && o.pair != "f32") { fprintf(stderr, "unknown --pair=%s\n", o.pair.c_str()); usage(); }
  if (o.heads < 1 || o.heads > GI_NB) { fprintf(stderr, "--heads must be 1 to %d\n", GI_NB); usage(); }
  if (o.noBaseline && o.time) { fprintf(stderr, "--no-baseline checks only: add --no-time\n"); usage(); }
  if (o.n < 1) { fprintf(stderr, "--n must be positive\n"); usage(); }
  return o;
}
static InputScales scalesFor(const std::string& name) {
  if (name == "wide") return {4.f, 20.f, 4.f, 3.f};
  return {1.f, 1.f, 1.f, 1.f};
}
// cf-af3's grid rows a chunk (pairtrack.cuh, gridAttention) with room to spare: max(256, 2^19 / n), at most n
static int defaultChunk(int n) { return std::min(n, std::max(256, (1 << 19) / n)); }

struct Bufs {
  __half *out = nullptr, *bias = nullptr;
};
struct Problem {
  void* pair = nullptr;
  bool bf16 = true, real = false;
  int n = 0, heads = 0, stride = 0, chunk = 0;
  bool tr = false, swap = false;
  float *lnScale = nullptr, *lnOffset = nullptr, *qb = nullptr;
  __half *wq = nullptr, *wb = nullptr;
  Bufs base, impl, impl2;
  unsigned char* biasValid = nullptr;
  size_t outElems = 0, biasElems = 0;
};
template <class T>
static T* upload(const std::vector<T>& v) {   // (never freed: weights are cached by address, see trimul's bench)
  T* d;
  HK(hipMalloc(&d, v.size() * sizeof(T)));
  HK(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}
static Problem makeProblem(const Options& o) {
  Problem p;
  GridDump dump;
  GridWeights w;
  p.bf16 = o.pair != "f32"; p.n = o.n; p.heads = o.heads; p.tr = o.tr; p.swap = o.swap;
  if (!o.inputs.empty()) {
    dump = readGridDump(o.inputs);
    p.n = dump.n; p.heads = dump.heads; p.tr = dump.tr; p.swap = dump.swap; p.real = true;
    if (o.pair.empty()) p.bf16 = dump.bf16;
    if (p.bf16 && !dump.bf16) { fprintf(stderr, "--pair=bf16 would round an f32 dump\n"); exit(1); }
    w = dump.w;
  } else {
    w = makeGridWeights(scalesFor(o.scales), o.seed * 7919 + 1, p.heads, o.qb);
  }
  const int n = p.n;
  const size_t rows = (size_t)n * n, bytes = rows * C * (p.bf16 ? 2 : 4);
  HK(hipMalloc(&p.pair, bytes));
  if (!o.inputs.empty()) {
    if (p.bf16 == dump.bf16) {
      HK(hipMemcpy(p.pair, dump.pair.data(), bytes, hipMemcpyHostToDevice));
    } else {
      std::vector<float> wide(rows * C);
      for (size_t i = 0; i < wide.size(); ++i) {
        uint16_t b;
        memcpy(&b, dump.pair.data() + 2 * i, 2);
        wide[i] = bf16ToFloat(b);
      }
      HK(hipMemcpy(p.pair, wide.data(), bytes, hipMemcpyHostToDevice));
    }
  } else {
    fillPairK<<<4096, 256>>>(p.pair, p.bf16, rows, scalesFor(o.scales), o.seed, false);
    HK(hipGetLastError());
  }
  p.lnScale = upload(w.lnScale); p.lnOffset = upload(w.lnOffset); p.wq = upload(w.wq); p.wb = upload(w.wb);
  if (!w.qb.empty()) p.qb = upload(w.qb);
  p.stride = (n + 7) / 8 * 8;
  p.chunk = o.chunk > 0 ? std::min(o.chunk, n) : defaultChunk(n);
  p.outElems = ((size_t)p.chunk * n + OUT_SLACK_ROWS) * GI_NQ;
  p.biasElems = (size_t)p.heads * n * p.stride;
  for (Bufs* b : {&p.base, &p.impl, &p.impl2}) {
    HK(hipMalloc(&b->out, p.outElems * 2)); HK(hipMalloc(&b->bias, p.biasElems * 2));
  }
  HK(hipMalloc(&p.biasValid, p.biasElems));
  biasValidK<<<1024, 256>>>(p.biasValid, p.heads, n, p.stride);
  HK(hipGetLastError());
  HK(hipDeviceSynchronize());
  return p;
}
static void freeProblem(Problem& p) {
  HK(hipFree(p.pair)); HK(hipFree(p.biasValid));
  for (Bufs* b : {&p.base, &p.impl, &p.impl2}) { HK(hipFree(b->out)); HK(hipFree(b->bias)); }
  p = Problem{};
}

// A direction's calls as cf-af3 makes them: the first covers every row (the LN and the bias) and the first chunk's
// q, k, v and gate; each later one a chunk of grid rows, no bias
static GridInArgs argsFor(const Problem& p, const Bufs& b, int r0) {
  GridInArgs a{};
  a.pair = static_cast<const float*>(p.pair); a.pairBf16 = p.bf16; a.n = p.n; a.C = C;
  a.lnScale = p.lnScale; a.lnOffset = p.lnOffset; a.wq = p.wq; a.qb = p.qb; a.tr = p.tr; a.out = b.out;
  a.heads = p.heads; a.stride = p.stride; a.stream = STREAM;
  const size_t n = p.n;
  if (r0 == 0) {
    a.q0 = 0; a.rows = n * n; a.wlo = 0; a.whi = (size_t)p.chunk * n >= n * n ? SIZE_MAX : (size_t)p.chunk * n;
    a.wb = p.wb; a.bias = b.bias; a.swap = p.tr && p.swap;
  } else {
    a.q0 = (size_t)r0 * n; a.rows = (size_t)std::min(p.chunk, p.n - r0) * n; a.wlo = 0; a.whi = SIZE_MAX;
  }
  return a;
}
static GridCall callOf(const GridInArgs& a) {
  GridCall g;
  g.n = a.n; g.heads = a.heads; g.stride = a.stride; g.q0 = a.q0; g.rows = a.rows; g.wlo = a.wlo;
  g.wRows = std::min(a.whi, a.rows) - a.wlo; g.tr = a.tr; g.swap = a.swap; g.bias = a.bias != nullptr;
  return g;
}
static void fill(const Problem& p, const Bufs& b) {
  HK(hipMemsetAsync(b.out, 0xff, p.outElems * 2, STREAM)); HK(hipMemsetAsync(b.bias, 0xff, p.biasElems * 2, STREAM));
}
static void launch(const Impl& f, const Problem& p, const Bufs& b, int r0) {
  fill(p, b);
  f(argsFor(p, b, r0));
  HK(hipGetLastError());
}

static BufStats bufStats(const __half* x, const __half* y, size_t count, size_t total, const unsigned char* valid) {
  BufStats* d;
  HK(hipMalloc(&d, sizeof(BufStats)));
  HK(hipMemset(d, 0, sizeof(BufStats)));
  bufStatsK<<<4096, 256>>>(x, y, count, total, FILL, valid, d);
  HK(hipGetLastError());
  BufStats h;
  HK(hipMemcpy(&h, d, sizeof h, hipMemcpyDeviceToHost));
  HK(hipFree(d));
  return h;
}
static std::vector<size_t> checkedRows(const GridCall& g, long k) {
  std::vector<size_t> r;
  if (k <= 0 || g.rows <= (size_t)k) {
    for (size_t i = 0; i < g.rows; ++i) r.push_back(i);
    return r;
  }
  r = {0, 1, g.rows - 2, g.rows - 1};
  if (g.wRows < g.rows) { r.push_back(g.wlo + g.wRows - 1); r.push_back(g.wlo + g.wRows); }
  for (long i = 1; i < k; ++i) r.push_back(std::min(g.rows - 1, g.rows * i / k + i % 7));
  std::sort(r.begin(), r.end());
  r.erase(std::unique(r.begin(), r.end()), r.end());
  return r;
}
struct ErrStats {
  double relRms = 0, floorRelRms = 0, maxAbs = 0, refMaxAbs = 0;
  unsigned long long nonFinite = 0, count = 0, big = 0, misround = 0;
};
struct RefSet {
  std::vector<size_t> rows;
  size_t* dRows = nullptr;
  double* dRef = nullptr;
};
static RefSet reference(const Problem& p, const GridCall& g, long k) {
  RefSet r;
  r.rows = checkedRows(g, k);
  HK(hipMalloc(&r.dRows, r.rows.size() * sizeof(size_t)));
  HK(hipMalloc(&r.dRef, r.rows.size() * (GI_NQ + GI_NB) * sizeof(double)));
  HK(hipMemcpy(r.dRows, r.rows.data(), r.rows.size() * sizeof(size_t), hipMemcpyHostToDevice));
  for (size_t at = 0; at < r.rows.size(); at += 1u << 20) {
    const unsigned blocks = (unsigned)std::min<size_t>(1u << 20, r.rows.size() - at);
    gridReferenceK<<<blocks, C>>>(p.pair, p.bf16, g, p.lnScale, p.lnOffset, p.wq, p.qb, p.wb, r.dRows + at,
                                  r.dRef + at * (GI_NQ + GI_NB));
    HK(hipGetLastError());
  }
  return r;
}
static void compareTo(const RefSet& r, const Bufs& b, const GridCall& g, ErrStats (&out)[2]) {
  TensorStats* d;
  double* bar;
  HK(hipMalloc(&d, 2 * sizeof(TensorStats)));
  HK(hipMalloc(&bar, 2 * sizeof(double)));
  HK(hipMemset(d, 0, 2 * sizeof(TensorStats)));
  gridCompareK<<<4096, 256>>>(b.out, b.bias, g, r.dRef, r.dRows, r.rows.size(), 0, bar, d);
  HK(hipGetLastError());
  TensorStats h[2];
  HK(hipMemcpy(h, d, sizeof h, hipMemcpyDeviceToHost));
  const double bars[2] = {TOL_MAX_REL * h[0].refMaxAbs, TOL_MAX_REL * h[1].refMaxAbs};
  HK(hipMemcpy(bar, bars, sizeof bars, hipMemcpyHostToDevice));
  gridCompareK<<<4096, 256>>>(b.out, b.bias, g, r.dRef, r.dRows, r.rows.size(), 1, bar, d);
  HK(hipGetLastError());
  HK(hipMemcpy(h, d, sizeof h, hipMemcpyDeviceToHost));
  for (int k = 0; k < 2; ++k) {
    ErrStats& e = out[k];
    e.relRms = h[k].sr > 0 ? std::sqrt(h[k].se / h[k].sr) : (h[k].se > 0 ? INFINITY : 0);
    e.floorRelRms = h[k].sr > 0 ? std::sqrt(h[k].sf / h[k].sr) : 0;
    e.maxAbs = h[k].maxAbs; e.refMaxAbs = h[k].refMaxAbs; e.nonFinite = h[k].nonFinite; e.count = h[k].count; e.big = h[k].big;
    e.misround = h[k].misround;
  }
  HK(hipFree(d)); HK(hipFree(bar));
}

struct CheckResult {
  GridCall g{};
  size_t rowsChecked = 0;
  ErrStats base[2], mine[2];
  BufStats vsBase[2]{}, repeat[2]{}, baseSelf[2]{};
  double bar[2] = {}, vsBaseRelRms[2] = {};
  bool deterministic = false, ok = false;
};
// one call (r0 = 0: the first, with the bias; else the chunk of grid rows from r0)
static CheckResult check(const Options& o, Problem& p, const Impl& impl, int r0) {
  CheckResult c;
  launch(o.noBaseline ? impl : impls().at("baseline").first, p, p.base, r0);
  launch(impl, p, p.impl, r0);
  launch(impl, p, p.impl2, r0);
  HK(hipDeviceSynchronize());
  c.g = callOf(argsFor(p, p.impl, r0));
  const size_t outCount = c.g.wRows * GI_NQ;
  const int tensors = c.g.bias ? 2 : 1;
  for (int k = 0; k < tensors; ++k) {
    const size_t count = k ? p.biasElems : outCount, total = k ? p.biasElems : p.outElems;
    const unsigned char* valid = k ? p.biasValid : nullptr;
    const __half *bi = k ? p.impl.bias : p.impl.out, *b2 = k ? p.impl2.bias : p.impl2.out, *bb = k ? p.base.bias : p.base.out;
    c.repeat[k] = bufStats(b2, bi, count, total, valid);
    c.vsBase[k] = bufStats(bi, bb, count, total, valid);
    c.baseSelf[k] = bufStats(bb, bb, count, total, valid);
  }
  c.deterministic = c.repeat[0].bitsDiffer + c.repeat[1].bitsDiffer == 0;
  RefSet r = reference(p, c.g, o.checkRows);
  c.rowsChecked = r.rows.size();
  compareTo(r, p.base, c.g, c.base);
  compareTo(r, p.impl, c.g, c.mine);
  HK(hipFree(r.dRows)); HK(hipFree(r.dRef));
  const double kk = p.real ? TOL_VS_BASELINE_ERR : TOL_VS_BASELINE_ERR_GEN;
  c.ok = c.deterministic;
  for (int t = 0; t < tensors; ++t) {
    const ErrStats &m = c.mine[t], &b = c.base[t];
    c.bar[t] = std::max(kk * b.relRms, TOL_FLOOR_MULT * m.floorRelRms);
    c.vsBaseRelRms[t] = c.vsBase[t].sy > 0 ? std::sqrt(c.vsBase[t].se / c.vsBase[t].sy) : (c.vsBase[t].se > 0 ? INFINITY : 0);
    c.ok = c.ok && m.nonFinite == 0 && c.vsBase[t].nonFinite == 0 && c.vsBase[t].touched == 0 && m.big <= b.big &&
           m.relRms <= c.bar[t] && c.vsBaseRelRms[t] <= TOL_VS_BASELINE_REL_RMS;
  }
  return c;
}
static void printCheck(const Options& o, const Problem& p, const CheckResult& c, const char* what) {
  const GridCall& g = c.g;
  printf("correctness, %s: q0 %zu rows %zu window %zu..%zu bias %s; %zu checked rows; n %d heads %d tr %d swap %d qb %s "
         "pair %s; inputs %s\n", what, g.q0, g.rows, g.wlo, g.wlo + g.wRows, g.bias ? "yes" : "no", c.rowsChecked, p.n,
         p.heads, g.tr, g.swap, p.qb ? "yes" : "no", p.bf16 ? "bf16" : "f32",
         o.inputs.empty() ? o.scales.c_str() : o.inputs.c_str());
  if (o.noBaseline) printf("  (--no-baseline: the \"baseline\" lines below are the implementation itself)\n");
  for (int t = 0; t < (g.bias ? 2 : 1); ++t) {
    const ErrStats &b = c.base[t], &m = c.mine[t];
    printf("  %-4s storage floor relRMS %.3e | baseline vs fp64 relRMS %.3e maxAbs/max|ref| %.3e | %s vs fp64 relRMS %.3e "
           "maxAbs/max|ref| %.3e non-finite %llu big %llu (baseline %llu) | vs baseline relRMS %.3e, %llu differ, "
           "non-finite %llu, padding written %llu (baseline %llu)\n", TENSOR[t], m.floorRelRms, b.relRms, b.refMaxAbs > 0 ? b.maxAbs / b.refMaxAbs : 0.0,
           o.impl.c_str(), m.relRms, m.refMaxAbs > 0 ? m.maxAbs / m.refMaxAbs : 0.0, m.nonFinite, m.big, b.big, c.vsBaseRelRms[t],
           c.vsBase[t].bitsDiffer, c.vsBase[t].nonFinite, c.vsBase[t].touched, c.baseSelf[t].touched);
  }
  for (int t = 0; t < (g.bias ? 2 : 1); ++t)
    printf("  %-4s elements not the reference rounded once%s: baseline %llu, %s %llu of %llu; relRMS baseline %.6e, %s "
           "%.6e (ratio %.6f)\n", TENSOR[t], o.refLn16 ? " (--ref=ln16)" : "", c.base[t].misround, o.impl.c_str(),
           c.mine[t].misround, c.mine[t].count, c.base[t].relRms, o.impl.c_str(), c.mine[t].relRms,
           c.base[t].relRms > 0 ? c.mine[t].relRms / c.base[t].relRms : 0.0);
  printf("  %s repeat run identical: %s\n", o.impl.c_str(), c.deterministic ? "yes" : "NO");
  printf("CHECK %s (%s): relRMS vs fp64 out %.3e <= %.3e", c.ok ? "PASS" : "FAIL", what, c.mine[0].relRms, c.bar[0]);
  if (g.bias) printf(", bias %.3e <= %.3e", c.mine[1].relRms, c.bar[1]);
  printf(" (max of %.2g x baseline, %.1f x floor)\n", p.real ? TOL_VS_BASELINE_ERR : TOL_VS_BASELINE_ERR_GEN, TOL_FLOOR_MULT);
}
// the first call and, where there is one, the last (a partial chunk)
static bool checkAll(const Options& o, Problem& p, bool print) {
  const Impl& impl = impls().at(o.impl).first;
  bool ok = true;
  const CheckResult first = check(o, p, impl, 0);
  if (print) printCheck(o, p, first, "first call");
  ok = ok && first.ok;
  if (p.chunk < p.n) {
    const int last = (p.n - 1) / p.chunk * p.chunk;
    const CheckResult c = check(o, p, impl, last);
    if (print) printCheck(o, p, c, "last chunk");
    ok = ok && c.ok;
  }
  return ok;
}

static int sweep(Options o) {
  const int ns[] = {1, 2, 3, 5, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 100, 127, 129, 200, 257};
  struct Form { bool tr, swap, qb; int heads, chunk; };
  const Form forms[] = {{false, false, true, 4, 0}, {true, false, true, 4, 0}, {true, true, true, 4, 0},
                        {false, false, false, 16, 0}, {true, true, true, 4, 7}, {false, false, true, 1, 3}};
  int failed = 0, total = 0;
  printf("SWEEP %s: n x call form x pair type, every row checked\n", o.impl.c_str());
  o.checkRows = 0;
  for (const char* pair : {"bf16", "f32"})
    for (int n : ns)
      for (const Form& f : forms) {
        o.n = n; o.tr = f.tr; o.swap = f.swap; o.qb = f.qb; o.heads = f.heads; o.chunk = f.chunk; o.pair = pair; ++o.seed;
        o.scales = (total % 3 == 1) ? "wide" : "typical";
        Problem p = makeProblem(o);
        const bool ok = checkAll(o, p, false);
        failed += !ok; ++total;
        printf("%s %-4s n %4d tr %d swap %d qb %d heads %2d chunk %3d %s\n", ok ? "ok  " : "FAIL", pair, n, f.tr, f.swap,
               f.qb, f.heads, p.chunk, o.scales.c_str());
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
// a direction's calls, the first through the last chunk, timed as one span
static void direction(const Impl& f, const Problem& p, const Bufs& b) {
  for (int r0 = 0; r0 < p.n; r0 += p.chunk) f(argsFor(p, b, r0));
}
static void timeOnce(const Impl& f, const Problem& p, const Bufs& b, int warmup, int iters, Timing& t) {
  for (int i = 0; i < warmup; ++i) direction(f, p, b);
  std::vector<hipEvent_t> ev(2 * iters);
  for (auto& e : ev) HK(hipEventCreate(&e));
  for (int i = 0; i < iters; ++i) {
    HK(hipEventRecord(ev[2 * i], STREAM));
    direction(f, p, b);
    HK(hipEventRecord(ev[2 * i + 1], STREAM));
  }
  HK(hipEventSynchronize(ev.back()));
  for (int i = 0; i < iters; ++i) { float ms; HK(hipEventElapsedTime(&ms, ev[2 * i], ev[2 * i + 1])); t.ms.push_back(ms); }
  for (auto& e : ev) HK(hipEventDestroy(e));
}
static void report(const char* name, const Timing& t, const Problem& p) {
  const double rows = (double)p.n * p.n, calls = (p.n + p.chunk - 1) / p.chunk;
  const double flop = 2.0 * C * (GI_NQ + GI_NB) * rows;
  const double reread = rows - std::min<double>(rows, (double)p.chunk * p.n);   // rows read by the first call and a chunk
  const double bytes = (rows + reread) * C * (p.bf16 ? 2 : 4) + rows * GI_NQ * 2 + rows * p.heads * 2;
  const double med = pct(t.ms, 0.5), tflops = flop / (med * 1e-3) / 1e12;
  printf("TIME %-10s n %d (%.0f calls, chunk %d): median %.3f ms (p10 %.3f, p90 %.3f, min %.3f; %zu directions)  %.1f "
         "TFLOP/s = %.2f%% of %.0f  %.0f GB/s\n", name, p.n, calls, p.chunk, med, pct(t.ms, 0.1), pct(t.ms, 0.9),
         pct(t.ms, 0.0), t.ms.size(), tflops, 100 * tflops / PEAK_F16_TFLOPS, PEAK_F16_TFLOPS, bytes / (med * 1e-3) / 1e9);
}
static void timeAll(const Options& o, Problem& p) {
  std::vector<std::string> names = {"baseline"};
  if (o.impl != "baseline") names.push_back(o.impl);
  std::map<std::string, Timing> t;
  for (int r = 0; r < o.repeats; ++r) {
    for (size_t k = 0; k < names.size(); ++k) {
      const std::string& nm = names[(k + r) % names.size()];
      timeOnce(impls().at(nm).first, p, nm == "baseline" ? p.base : p.impl, o.warmup, o.iters, t[nm]);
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
#include GRIDIN_CANDIDATE_SOURCE
