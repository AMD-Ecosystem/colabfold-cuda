// ESMFold2's 256-channel triangle multiplication input-stage harness: the triIn256K form ESMFold2 runs on HIP (the
// baseline) and a candidate behind one interface (tri_in256.h), checked against an fp64 reference before anything is
// timed. README.md has the usage.
#include "../../../af3/src/flash.cuh"   // (first: fusedtriangle.cuh uses its ccOf before including it)
#include "../../../af3/src/fused256.cuh"
#include "reference.cuh"
#include "tri_in256.h"
#include <functional>
#include <map>

// The correctness bar (README.md, "Correctness"), for each of a, b and t2 over the checked real rows against fp64:
// relative RMS error at most TOL_VS_BASELINE_ERR (real activations) or TOL_VS_BASELINE_ERR_GEN (generated inputs)
// times the baseline's on the same inputs, but never asked to be below TOL_FLOOR_MULT times the storage floor (the
// error of storing the exact value in f16); no element off by more than TOL_MAX_REL of max |ref| and one unit in the
// last place; the whole plane against the baseline within TOL_VS_BASELINE_REL_RMS; the second run bitwise identical;
// a and b exactly zero outside the n x n square and at masked pairs (also when the pair holds NaN or Inf there); no
// non-finite value in a real row.
constexpr double TOL_VS_BASELINE_ERR = 1.0;
constexpr double TOL_VS_BASELINE_ERR_GEN = 1.05;
constexpr double TOL_FLOOR_MULT = 1.5;
constexpr double TOL_MAX_REL = 2e-2;
constexpr double TOL_VS_BASELINE_REL_RMS = 1e-2;
constexpr double PEAK_F16_TFLOPS = 2500.0;   // MI355X dense FP16 matrix, spec sheet
constexpr int C = TRI_C;
static const char* TENSOR[3] = {"a", "b", "t2"};

using Impl = std::function<void(const TriIn256Args&)>;

// ESMFold2's call on HIP (ef2/src/trunk.cuh: bf16Mma() is false there, so triangle256As<half, float> -> triIn256 ->
// triIn256Form<4, half, 1, 2>, the form triIn256 picks when fused256Big() && twoTiles; ensureBaselineForm checks
// that this device would pick it). The tiled weight is cached by the weights' addresses, as ESMFold2 caches it by name.
constexpr int BASE_WARPS = 4, BASE_XROUNDS = 1, BASE_MT = 2, BASE_R = 16 * BASE_WARPS * BASE_MT;
constexpr int BASE_MB = ((C == 128 && BASE_WARPS == 4 && BASE_MT == 2) ||
                         (C == 256 && BASE_WARPS == 4 && BASE_XROUNDS == 1 && BASE_MT == 1)) ? 4
                      : (C == 256 && BASE_WARPS == 8 && BASE_XROUNDS == 1 && BASE_MT == 1) ? 2 : 1;
#define BASE_KERNEL triIn256K<C, BASE_WARPS, half, BASE_XROUNDS, false, float, BASE_MT, BASE_MB, half>
static const half* baselineTiles(const __half* wpg, const __half* wg) {
  static std::map<std::pair<const __half*, const __half*>, half*> cache;
  auto it = cache.find({wpg, wg});
  if (it != cache.end()) return it->second;
  half* wt;
  HK(hipMalloc(&wt, triInTileHalves(C) * sizeof(half)));   // (never freed: cached by address)
  tileTriIn(reinterpret_cast<const half*>(wpg), reinterpret_cast<const half*>(wg), C, 16, wt);
  HK(hipGetLastError());
  return cache[{wpg, wg}] = wt;
}
static void runBaseline(const TriIn256Args& a) {
  PAIR16 = false;
  const half* wt = baselineTiles(a.wpg, a.wg);
  const size_t pp = (size_t)a.np * a.np;
  const size_t smem = std::max((size_t)BASE_R * (C + 8) * 2, triIn256Smem<half>(C, BASE_WARPS * BASE_MT));
  static bool attr = false;
  if (!attr) { smemAttr((BASE_KERNEL), (int)smem); attr = true; }
  BASE_KERNEL<<<(unsigned)((pp + BASE_R - 1) / BASE_R), 32 * BASE_WARPS, smem, a.stream>>>(
    a.pair, a.mask, a.lnScale, a.lnOffset, wt, reinterpret_cast<half*>(a.a), reinterpret_cast<half*>(a.b),
    reinterpret_cast<half*>(a.t2), a.n, a.np, a.cs, nullptr, RectMap{});
}
// ef2/src/fused256.cuh's choice: fused256Big() (the 8-warp forms' shared memory fits a block) and twoTiles (an SM holds
// two of them). Elsewhere ESMFold2 runs another form, which this harness does not replicate.
static void ensureBaselineForm() {
  const size_t triIn = (size_t)128 * (256 + 8) * 2, triOut = (size_t)256 * 65 * 4 + 2 * 64 * 4,
               transUp = transitionUpSmem<256, 8>();
  const bool big = fitsSmem(std::max({triIn, triOut, transUp}));
  int dev, perSm = 0;
  HK(hipGetDevice(&dev));
  HK(hipDeviceGetAttribute(&perSm, hipDeviceAttributeMaxSharedMemoryPerMultiprocessor, dev));
  const bool twoTiles = (size_t)perSm >= 2 * (triIn + 1024);
  printf("baseline form: triIn256K<256, 4, half, 1, false, float, 2, %d, half> (fused256Big %d: smem limit %zu; twoTiles "
         "%d: %d B an SM)\n", BASE_MB, big, smemLimit(), twoTiles, perSm);
  if (!big || !twoTiles) {
    fprintf(stderr, "this device would not run ESMFold2's triIn256Form<4, half, 1, 2>: the baseline does not apply\n");
    exit(1);
  }
}
static const std::map<std::string, std::pair<Impl, const char*>>& impls() {
  static const std::map<std::string, std::pair<Impl, const char*>> m = {
    {"baseline", {runBaseline, "triIn256Form<4, half, 1, 2> -> triIn256K (ESMFold2 on HIP)"}},
    {"candidate", {triIn256Candidate, triIn256CandidateName()}},
  };
  return m;
}

struct Options {
  int n = 1208, warmup = 3, iters = 10, repeats = 3;
  long checkRows = 1 << 16;    // 0: every row
  std::string impl = "baseline", inputs, scales = "typical", inputCase = "random", mask = "none";
  uint64_t seed = 1;
  bool time = true, sweep = false, padtest = false, noBaseline = false, refLn16 = false;
};
static void usage() {
  fprintf(stderr,
          "bench [--n=N] [--impl=baseline|candidate] [--scales=typical|wide] [--case=random|constant]\n"
          "      [--mask=none|ones|random] [--inputs=DUMP_DIR] [--seed=S] [--check-rows=K (0: all)] [--warmup=W]\n"
          "      [--iters=I] [--repeats=P] [--ref=ln16] [--no-time] [--no-baseline]\n"
          "bench --sweep [--impl=...]     correctness only, over awkward sizes and every input case\n"
          "bench --padtest [--impl=...]   NaN and Inf in the masked pairs\n");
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
    else if (const char* v = val("--scales")) o.scales = v;
    else if (const char* v = val("--case")) o.inputCase = v;
    else if (const char* v = val("--mask")) o.mask = v;
    else if (const char* v = val("--inputs")) o.inputs = v;
    else if (const char* v = val("--seed")) o.seed = strtoull(v, nullptr, 10);
    else if (const char* v = val("--check-rows")) o.checkRows = atol(v);
    else if (const char* v = val("--warmup")) o.warmup = atoi(v);
    else if (const char* v = val("--iters")) o.iters = atoi(v);
    else if (const char* v = val("--repeats")) o.repeats = atoi(v);
    else if (!strcmp(s, "--ref=ln16")) {   // (see REF_LN16 in reference.cuh)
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
  if (o.inputCase != "random" && o.inputCase != "constant") { fprintf(stderr, "unknown --case=%s\n", o.inputCase.c_str()); usage(); }
  if (o.mask != "none" && o.mask != "ones" && o.mask != "random") { fprintf(stderr, "unknown --mask=%s\n", o.mask.c_str()); usage(); }
  if (!o.inputs.empty() && (o.inputCase != "random" || o.mask != "none")) {
    fprintf(stderr, "--case and --mask apply to generated inputs only\n"); usage();
  }
  if (o.noBaseline && o.time) { fprintf(stderr, "--no-baseline checks only: add --no-time\n"); usage(); }
  if (o.n < 1) { fprintf(stderr, "--n must be positive\n"); usage(); }
  return o;
}
static InputScales scalesFor(const std::string& name) {
  // typical: LayerNorm'd rows of about unit size into weights of unit gain; wide: input channels 20 times the others,
  // projections 4 times and gate logits of standard deviation about 3 (the sigmoid's saturated ends)
  if (name == "wide") return {4.f, 20.f, 4.f, 3.f};
  return {1.f, 1.f, 1.f, 1.f};
}

struct OutBufs {
  __half *a = nullptr, *b = nullptr, *t2 = nullptr;
  Outputs view() const { return {a, b, t2}; }
};
struct Problem {
  TriIn256Args args{};
  float* pair = nullptr;
  float* mask = nullptr;
  OutBufs base, impl, impl2;
  HostWeights w;
  bool real = false;   // a dump's activations
};
// Weight buffers are never freed: the baseline's tiles (and a candidate's packing) are cached by the weight's address,
// so a later problem's weights must never reuse a freed one's.
static void uploadWeights(Problem& p) {
  float *sc, *of;
  __half *wpg, *wg;
  HK(hipMalloc(&sc, C * 4)); HK(hipMalloc(&of, C * 4));
  HK(hipMalloc(&wpg, p.w.wpg.size() * 2)); HK(hipMalloc(&wg, p.w.wg.size() * 2));
  HK(hipMemcpy(sc, p.w.lnScale.data(), C * 4, hipMemcpyHostToDevice));
  HK(hipMemcpy(of, p.w.lnOffset.data(), C * 4, hipMemcpyHostToDevice));
  HK(hipMemcpy(wpg, p.w.wpg.data(), p.w.wpg.size() * 2, hipMemcpyHostToDevice));
  HK(hipMemcpy(wg, p.w.wg.data(), p.w.wg.size() * 2, hipMemcpyHostToDevice));
  p.args.lnScale = sc; p.args.lnOffset = of; p.args.wpg = wpg; p.args.wg = wg;
}
static void allocOut(OutBufs& o, size_t cs) {
  HK(hipMalloc(&o.a, cs * C * 2)); HK(hipMalloc(&o.b, cs * C * 2)); HK(hipMalloc(&o.t2, cs * C * 2));
}
static void freeOut(OutBufs& o) { HK(hipFree(o.a)); HK(hipFree(o.b)); HK(hipFree(o.t2)); }
static Problem makeProblem(const Options& o) {
  Problem p;
  int n = o.n;
  Dump dump;
  if (!o.inputs.empty()) {
    dump = readDump(o.inputs);
    n = dump.meta.n;
    p.real = true;
  }
  const size_t rows = (size_t)n * n;
  HK(hipMalloc(&p.pair, rows * C * 4));
  const InputScales s = scalesFor(o.scales);
  if (p.real) {
    HK(hipMemcpy(p.pair, dump.pair.data(), rows * C * 4, hipMemcpyHostToDevice));
    if (dump.hasMask) {
      HK(hipMalloc(&p.mask, rows * 4));
      HK(hipMemcpy(p.mask, dump.mask.data(), rows * 4, hipMemcpyHostToDevice));
    }
    p.w = dump.w;
  } else {
    fillPairK<<<4096, 256>>>(p.pair, rows, s, o.seed, o.inputCase == "constant");
    HK(hipGetLastError());
    if (o.mask != "none") {
      HK(hipMalloc(&p.mask, rows * 4));
      if (o.mask == "random") {
        fillMaskK<<<1024, 256>>>(p.mask, n, o.seed * 131 + 7);
        HK(hipGetLastError());
      } else {
        const std::vector<float> ones(rows, 1.f);
        HK(hipMemcpy(p.mask, ones.data(), rows * 4, hipMemcpyHostToDevice));
      }
    }
    p.w = makeWeights(s, o.seed * 7919 + 1);
  }
  uploadWeights(p);
  const int np = (n + 7) / 8 * 8;
  const size_t cs = (size_t)np * np;
  for (OutBufs* b : {&p.base, &p.impl, &p.impl2}) allocOut(*b, cs);
  HK(hipDeviceSynchronize());
  p.args.pair = p.pair; p.args.mask = p.mask; p.args.n = n; p.args.np = np; p.args.cs = cs; p.args.C = C;
  p.args.stream = STREAM;
  return p;
}
static void freeProblem(Problem& p) {
  HK(hipFree(p.pair));
  if (p.mask) HK(hipFree(p.mask));
  for (OutBufs* b : {&p.base, &p.impl, &p.impl2}) freeOut(*b);
  p = Problem{};
}
// the outputs filled with NaN (0xffff) first, so that an element left unwritten shows
static void launch(const Impl& f, const Problem& p, const OutBufs& out) {
  const size_t bytes = p.args.cs * C * 2;
  HK(hipMemsetAsync(out.a, 0xff, bytes, STREAM)); HK(hipMemsetAsync(out.b, 0xff, bytes, STREAM));
  HK(hipMemsetAsync(out.t2, 0xff, bytes, STREAM));
  TriIn256Args a = p.args;
  a.a = out.a; a.b = out.b; a.t2 = out.t2;
  f(a);
  HK(hipGetLastError());
}

static PlaneStats planeStats(const OutBufs& x, const OutBufs& y, const Problem& p) {
  PlaneStats* d;
  HK(hipMalloc(&d, sizeof(PlaneStats)));
  HK(hipMemset(d, 0, sizeof(PlaneStats)));
  planeK<<<4096, 256>>>(x.view(), y.view(), p.args.n, p.args.np, p.args.cs, d);
  HK(hipGetLastError());
  PlaneStats h;
  HK(hipMemcpy(&h, d, sizeof(h), hipMemcpyDeviceToHost));
  HK(hipFree(d));
  return h;
}
// the rows checked against fp64: all of the padded plane when it has at most k rows (k 0: always), else the first and
// last rows, the corners of the square, and k spread over the plane off any tile's grid
static std::vector<size_t> checkedRows(const TriIn256Args& a, long k) {
  const size_t pp = a.cs;
  std::vector<size_t> r;
  if (k <= 0 || pp <= (size_t)k) {
    for (size_t i = 0; i < pp; ++i) r.push_back(i);
    return r;
  }
  const size_t n = a.n, np = a.np;
  r = {0, 1, pp - 2, pp - 1, n - 1, (n - 1) * np, (n - 1) * np + n - 1};
  for (long i = 1; i < k; ++i) r.push_back(std::min(pp - 1, pp * i / k + i % 7));
  std::sort(r.begin(), r.end());
  r.erase(std::unique(r.begin(), r.end()), r.end());
  return r;
}
struct RefSet {
  std::vector<size_t> rows;
  size_t* dRows = nullptr;
  double* dRef = nullptr;
};
static RefSet reference(const Problem& p, long k) {
  RefSet r;
  r.rows = checkedRows(p.args, k);
  HK(hipMalloc(&r.dRows, r.rows.size() * sizeof(size_t)));
  HK(hipMalloc(&r.dRef, r.rows.size() * 3 * C * sizeof(double)));
  HK(hipMemcpy(r.dRows, r.rows.data(), r.rows.size() * sizeof(size_t), hipMemcpyHostToDevice));
  const auto& a = p.args;
  for (size_t at = 0; at < r.rows.size(); at += 1u << 20) {   // (a grid dimension's limit, with room)
    const unsigned blocks = (unsigned)std::min<size_t>(1u << 20, r.rows.size() - at);
    referenceK<<<blocks, C>>>(a.pair, a.mask, a.n, a.np, a.lnScale, a.lnOffset, a.wpg, a.wg, r.dRows + at,
                              r.dRef + at * 3 * C);
    HK(hipGetLastError());
  }
  return r;
}
static void freeRef(RefSet& r) { HK(hipFree(r.dRows)); HK(hipFree(r.dRef)); }
struct ErrStats {
  double relRms = 0, floorRelRms = 0, maxAbs = 0, refMaxAbs = 0;
  unsigned long long nonFinite = 0, count = 0, maskedNonZero = 0, big = 0, misround = 0;
};
static void compareTo(const RefSet& r, const OutBufs& o, const Problem& p, ErrStats (&out)[3]) {
  TensorStats* d;
  double* bar;
  HK(hipMalloc(&d, 3 * sizeof(TensorStats)));
  HK(hipMalloc(&bar, 3 * sizeof(double)));
  HK(hipMemset(d, 0, 3 * sizeof(TensorStats)));
  const auto& a = p.args;
  compareK<<<4096, 256>>>(o.view(), r.dRef, r.dRows, r.rows.size(), a.n, a.np, a.cs, a.mask, 0, bar, d);
  HK(hipGetLastError());
  TensorStats h[3];
  HK(hipMemcpy(h, d, sizeof h, hipMemcpyDeviceToHost));
  double bars[3];
  for (int k = 0; k < 3; ++k) bars[k] = TOL_MAX_REL * h[k].refMaxAbs;
  HK(hipMemcpy(bar, bars, sizeof bars, hipMemcpyHostToDevice));
  compareK<<<4096, 256>>>(o.view(), r.dRef, r.dRows, r.rows.size(), a.n, a.np, a.cs, a.mask, 1, bar, d);
  HK(hipGetLastError());
  HK(hipMemcpy(h, d, sizeof h, hipMemcpyDeviceToHost));
  for (int k = 0; k < 3; ++k) {
    ErrStats& e = out[k];
    e.relRms = h[k].sr > 0 ? std::sqrt(h[k].se / h[k].sr) : (h[k].se > 0 ? INFINITY : 0);
    e.floorRelRms = h[k].sr > 0 ? std::sqrt(h[k].sf / h[k].sr) : 0;
    e.maxAbs = h[k].maxAbs; e.refMaxAbs = h[k].refMaxAbs; e.nonFinite = h[k].nonFinite; e.count = h[k].count;
    e.maskedNonZero = h[k].maskedNonZero; e.big = h[k].big; e.misround = h[k].misround;
  }
  HK(hipFree(d)); HK(hipFree(bar));
}

struct CheckResult {
  size_t rowsChecked = 0;
  ErrStats base[3], mine[3];
  PlaneStats vsBase{}, repeat{}, baseSelf{};
  double bar[3] = {}, vsBaseRelRms[3] = {};
  bool deterministic = false, ok = false;
};
static CheckResult check(const Options& o, Problem& p, const Impl& impl) {
  CheckResult c;
  // (--no-baseline: the implementation stands in for the baseline, so only the fixed rules and the fp64 numbers bind)
  launch(o.noBaseline ? impl : impls().at("baseline").first, p, p.base);
  launch(impl, p, p.impl);
  launch(impl, p, p.impl2);
  HK(hipDeviceSynchronize());
  c.repeat = planeStats(p.impl2, p.impl, p);
  c.deterministic = c.repeat.bitsDiffer[0] + c.repeat.bitsDiffer[1] + c.repeat.bitsDiffer[2] == 0;
  c.vsBase = planeStats(p.impl, p.base, p);
  c.baseSelf = planeStats(p.base, p.base, p);
  RefSet r = reference(p, o.checkRows);
  c.rowsChecked = r.rows.size();
  compareTo(r, p.base, p, c.base);
  compareTo(r, p.impl, p, c.mine);
  freeRef(r);
  const double k = p.real ? TOL_VS_BASELINE_ERR : TOL_VS_BASELINE_ERR_GEN;
  c.ok = c.deterministic && c.repeat.padNonZero == 0;
  for (int t = 0; t < 3; ++t) {
    const ErrStats &m = c.mine[t], &b = c.base[t];
    c.bar[t] = std::max(k * b.relRms, TOL_FLOOR_MULT * m.floorRelRms);
    c.vsBaseRelRms[t] = c.vsBase.sy[t] > 0 ? std::sqrt(c.vsBase.se[t] / c.vsBase.sy[t]) : (c.vsBase.se[t] > 0 ? INFINITY : 0);
    c.ok = c.ok && m.nonFinite == 0 && c.vsBase.nonFinite[t] == 0 && m.maskedNonZero == 0 && m.big == 0 &&
           m.relRms <= c.bar[t] && c.vsBaseRelRms[t] <= TOL_VS_BASELINE_REL_RMS;
  }
  return c;
}
static void printCheck(const Options& o, const Problem& p, const CheckResult& c) {
  const auto& a = p.args;
  printf("correctness: %zu checked rows of %zu (padded plane %d x %d, n %d); mask %s; inputs %s\n", c.rowsChecked, a.cs,
         a.np, a.np, a.n, a.mask ? "yes" : "no",
         o.inputs.empty() ? (o.inputCase + " " + o.scales + " mask " + o.mask).c_str() : o.inputs.c_str());
  if (o.noBaseline) printf("  (--no-baseline: the \"baseline\" lines below are the implementation itself)\n");
  for (int t = 0; t < 3; ++t) {
    const ErrStats &b = c.base[t], &m = c.mine[t];
    printf("  %-2s storage floor relRMS %.3e | baseline vs fp64 relRMS %.3e maxAbs/max|ref| %.3e | %s vs fp64 relRMS %.3e "
           "maxAbs/max|ref| %.3e non-finite %llu masked-nonzero %llu big %llu | vs baseline (all rows) relRMS %.3e, %llu "
           "differ, non-finite %llu\n", TENSOR[t], m.floorRelRms, b.relRms, b.refMaxAbs > 0 ? b.maxAbs / b.refMaxAbs : 0.0,
           o.impl.c_str(), m.relRms, m.refMaxAbs > 0 ? m.maxAbs / m.refMaxAbs : 0.0, m.nonFinite, m.maskedNonZero, m.big,
           c.vsBaseRelRms[t], c.vsBase.bitsDiffer[t], c.vsBase.nonFinite[t]);
  }
  for (int t = 0; t < 3; ++t)
    printf("  %-2s elements not the reference rounded once%s: baseline %llu, %s %llu of %llu; relRMS baseline %.6e, %s "
           "%.6e (ratio %.6f)\n", TENSOR[t], o.refLn16 ? " (--ref=ln16)" : "", c.base[t].misround, o.impl.c_str(),
           c.mine[t].misround, c.mine[t].count, c.base[t].relRms, o.impl.c_str(), c.mine[t].relRms,
           c.base[t].relRms > 0 ? c.mine[t].relRms / c.base[t].relRms : 0.0);
  printf("  baseline: non-finite in real rows a %llu b %llu t2 %llu, masked-nonzero a %llu b %llu, padding nonzero %llu\n",
         c.baseSelf.nonFinite[0], c.baseSelf.nonFinite[1], c.baseSelf.nonFinite[2], c.base[0].maskedNonZero,
         c.base[1].maskedNonZero, c.baseSelf.padNonZero);
  printf("  %s padding rows of a and b not zero: %llu; repeat run identical: %s\n", o.impl.c_str(), c.repeat.padNonZero,
         c.deterministic ? "yes" : "NO");
  printf("CHECK %s: relRMS vs fp64 a %.3e <= %.3e, b %.3e <= %.3e, t2 %.3e <= %.3e (max of %.2g x baseline, %.1f x floor); "
         "headroom %.2fx %.2fx %.2fx\n", c.ok ? "PASS" : "FAIL", c.mine[0].relRms, c.bar[0], c.mine[1].relRms, c.bar[1],
         c.mine[2].relRms, c.bar[2], p.real ? TOL_VS_BASELINE_ERR : TOL_VS_BASELINE_ERR_GEN, TOL_FLOOR_MULT,
         c.bar[0] / std::max(c.mine[0].relRms, 1e-300), c.bar[1] / std::max(c.mine[1].relRms, 1e-300),
         c.bar[2] / std::max(c.mine[2].relRms, 1e-300));
}

static int sweep(Options o) {
  const int ns[] = {1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 47, 63, 64, 65, 100, 127, 128, 129, 191, 255, 256, 257, 300};
  const char* cases[][3] = {{"random", "typical", "none"}, {"random", "wide", "random"}, {"constant", "typical", "ones"},
                            {"random", "typical", "random"}};
  int failed = 0, total = 0;
  printf("SWEEP %s: n x case, every row checked\n", o.impl.c_str());
  o.checkRows = 0;
  for (int n : ns)
    for (auto& kase : cases) {
      o.n = n; o.inputCase = kase[0]; o.scales = kase[1]; o.mask = kase[2]; ++o.seed;
      Problem p = makeProblem(o);
      const CheckResult c = check(o, p, impls().at(o.impl).first);
      failed += !c.ok; ++total;
      printf("%s n %4d %-8s %-7s mask %-6s: relRMS a %.3e b %.3e t2 %.3e (bars %.3e %.3e %.3e) vs baseline %.2e %.2e "
             "%.2e%s%s\n", c.ok ? "ok  " : "FAIL", n, kase[0], kase[1], kase[2], c.mine[0].relRms, c.mine[1].relRms,
             c.mine[2].relRms, c.bar[0], c.bar[1], c.bar[2], c.vsBaseRelRms[0], c.vsBaseRelRms[1], c.vsBaseRelRms[2],
             c.deterministic ? "" : "  NONDETERMINISTIC", c.repeat.padNonZero ? "  PADDING NOT ZERO" : "");
      if (!c.ok) printCheck(o, p, c);
      freeProblem(p);
    }
  printf("SWEEP %s: %d of %d failed\n", failed ? "FAIL" : "PASS", failed, total);
  return failed ? 2 : 0;
}
// NaN, Inf and -Inf in every channel of the masked pairs: the implementation's a and b must be exactly zero there and
// every real row finite (the baseline is reported, not required: it multiplies by the mask, so NaN survives)
static int padtest(Options o) {
  int failed = 0;
  o.checkRows = 0; o.mask = "random"; o.time = false;
  for (int n : {33, 130, 300}) {
    o.n = n; ++o.seed;
    Problem p = makeProblem(o);
    poisonMaskedK<<<1024, 256>>>(p.pair, p.mask, (size_t)n * n);
    HK(hipGetLastError());
    launch(impls().at(o.impl).first, p, p.impl);
    launch(impls().at("baseline").first, p, p.base);
    HK(hipDeviceSynchronize());
    RefSet r = reference(p, 0);
    ErrStats mine[3], base[3];
    compareTo(r, p.impl, p, mine);
    compareTo(r, p.base, p, base);
    freeRef(r);
    const PlaneStats self = planeStats(p.impl, p.impl, p);
    // (t2 of a masked pair is unconstrained: its row holds NaN, and the output stage never writes that pair)
    const bool ok = self.padNonZero == 0 && mine[0].maskedNonZero == 0 && mine[1].maskedNonZero == 0 &&
                    mine[0].nonFinite == 0 && mine[1].nonFinite == 0;
    printf("PADTEST %s n %d: %s a/b masked-nonzero %llu %llu, a/b non-finite %llu %llu, padding nonzero %llu | baseline "
           "a/b non-finite %llu %llu\n", ok ? "ok  " : "FAIL", n, o.impl.c_str(), mine[0].maskedNonZero,
           mine[1].maskedNonZero, mine[0].nonFinite, mine[1].nonFinite, self.padNonZero, base[0].nonFinite, base[1].nonFinite);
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
static void timeOnce(const Impl& f, const Problem& p, const OutBufs& out, int warmup, int iters, Timing& t) {
  TriIn256Args a = p.args;
  a.a = out.a; a.b = out.b; a.t2 = out.t2;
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
static void report(const char* name, const Timing& t, const TriIn256Args& a) {
  const double rows = (double)a.cs, flop = 2.0 * C * 5 * C * rows;
  const double bytes = (double)a.n * a.n * C * 4 + rows * 3 * C * 2;
  const double med = pct(t.ms, 0.5), tflops = flop / (med * 1e-3) / 1e12;
  printf("TIME %-10s n %d: median %.3f ms (p10 %.3f, p90 %.3f, min %.3f; %zu launches)  %.1f TFLOP/s = %.2f%% of %.0f  "
         "%.0f GB/s\n", name, a.n, med, pct(t.ms, 0.1), pct(t.ms, 0.9), pct(t.ms, 0.0), t.ms.size(), tflops,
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
      timeOnce(impls().at(nm).first, p, nm == "baseline" ? p.base : p.impl, o.warmup, o.iters, t[nm]);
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
  if (!o.noBaseline) ensureBaselineForm();   // (--no-baseline: a card where ESMFold2 takes another form)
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
#include TRI_IN256_CANDIDATE_SOURCE
