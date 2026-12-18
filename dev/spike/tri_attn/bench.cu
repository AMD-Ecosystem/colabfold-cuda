// Triangle attention harness: cf-af3's flashGrid2R launch (the baseline) and a candidate behind one interface
// (tri_attn.h), checked against an fp64 reference before anything is timed. README.md has the usage.
#include "../../../af3/src/flash.cuh"
#include "reference.cuh"
#include "tri_attn.h"
#include <algorithm>
#include <cstring>
#include <functional>
#include <map>

// The correctness bar (README.md, "Correctness"): against the fp64 reference on the checked rows, relative RMS error,
// max abs error over max |ref|, and relative RMS error no more than TOL_VS_BASELINE_ERR times the baseline's on the
// same inputs; and the whole output against the baseline's at twice the RMS bar.
constexpr double TOL_REL_RMS = 4e-3;
constexpr double TOL_MAX_REL = 2e-2;
constexpr double TOL_VS_BASELINE_ERR = 1.5;
constexpr double TOL_VS_BASELINE_REL_RMS = 2 * TOL_REL_RMS;
constexpr double PEAK_F16_TFLOPS = 2500.0;   // MI355X dense FP16 matrix, spec sheet

using Impl = std::function<void(const TriAttnArgs&)>;

// exactly cf-af3's call (pairtrack.cuh, the fused grid attention: no mask when every token is real, rows from 0,
// no query bias); on HIP this dispatches to flashGrid2R<32, 2, 32, 2, 2, false, true, half, false>
static void runBaseline(const TriAttnArgs& a) {
  flashGrid<half>(a.qkvg, a.bias, a.biasStride, nullptr, a.out, a.n, a.heads, TRI_HEAD_DIM, 0, a.rows, false, a.scale);
}
// the two-stage (cp.async) form cf-af3 takes on an Ampere-or-later NVIDIA card, for reference: on HIP its cp.async
// is a synchronous load and store
static void runTwoStage(const TriAttnArgs& a) {
  if (flash2RWideKeysFor(a.n))
    flashGrid2RRun<32, 2, 64, 2, 2, false, false, half, true>(a.qkvg, a.bias, a.biasStride, a.out, a.n, a.heads, a.rows, a.scale, nullptr);
  else
    flashGrid2RRun<32, 2, 48, 2, 2, false, false, half, true>(a.qkvg, a.bias, a.biasStride, a.out, a.n, a.heads, a.rows, a.scale, nullptr);
}
static const std::map<std::string, std::pair<Impl, const char*>>& impls() {
  static const std::map<std::string, std::pair<Impl, const char*>> m = {
    {"baseline", {runBaseline, "flashGrid2R<32,2,32,2,2,false,true,half,false> (cf-af3 on HIP)"}},
    {"twostage", {runTwoStage, "flashGrid2R<32,2,64|48,2,2,false,false,half,true> (cf-af3's NVIDIA form)"}},
    {"candidate", {triAttnCandidate, triAttnCandidateName()}},
  };
  return m;
}

struct Options {
  int n = 1208, heads = 4, warmup = 3, iters = 10, repeats = 3, checkRows = 4;
  long rows = -1;              // -1: cf-af3's chunk for n
  std::string impl = "baseline", inputs, scales = "typical";
  uint64_t seed = 1;
  bool time = true;
};
static void usage() {
  fprintf(stderr,
          "bench --n=N [--rows=R] [--impl=baseline|twostage|candidate] [--scales=typical|wide] [--inputs=DUMP_DIR]\n"
          "      [--seed=S] [--check-rows=K] [--warmup=W] [--iters=I] [--repeats=P] [--no-time]\n");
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
    else if (const char* v = val("--scales")) o.scales = v;
    else if (const char* v = val("--inputs")) o.inputs = v;
    else if (const char* v = val("--seed")) o.seed = strtoull(v, nullptr, 10);
    else if (const char* v = val("--check-rows")) o.checkRows = atoi(v);
    else if (const char* v = val("--warmup")) o.warmup = atoi(v);
    else if (const char* v = val("--iters")) o.iters = atoi(v);
    else if (const char* v = val("--repeats")) o.repeats = atoi(v);
    else if (!strcmp(s, "--no-time")) o.time = false;
    else { fprintf(stderr, "unknown argument %s\n", s); usage(); }
  }
  if (!impls().count(o.impl)) { fprintf(stderr, "unknown --impl=%s\n", o.impl.c_str()); usage(); }
  if (o.scales != "typical" && o.scales != "wide") { fprintf(stderr, "unknown --scales=%s\n", o.scales.c_str()); usage(); }
  return o;
}
// cf-af3's rows a launch with memory to spare (pairtrack.cuh: max(256, 2^19 / n), at most n)
static size_t cfRows(int n) { return std::min<size_t>(n, std::max<size_t>(256, ((size_t)1 << 19) / n)); }
static InputScales scalesFor(const std::string& name) {
  // typical: scores (scale q.k + bias, natural log) of standard deviation about 1.0 + 1.4; wide: about 9 + 5.5, a
  // softmax dominated by a few keys, and f16 scores past 50 in log2 units
  if (name == "wide") return {3.f, 3.f, 1.f, 3.f, 8.f};
  return {1.f, 1.f, 1.f, 2.f, 2.f};
}

struct Problem {
  TriAttnArgs args{};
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
  const int W = heads * TRI_HEAD_DIM, stride = (n + 7) / 8 * 8;
  if (!o.inputs.empty() && dump.biasStride != stride) { fprintf(stderr, "dump bias stride %d, expected %d\n", dump.biasStride, stride); exit(1); }
  p.qkvgCount = (rows * n + TRI_QUERY_PAD) * 4 * W; p.outCount = rows * n * W; p.biasCount = (size_t)heads * n * stride;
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
    HK(hipGetLastError());
  }
  HK(hipDeviceSynchronize());
  p.args = {p.qkvg, p.bias, stride, nullptr, n, heads, rows, 1.f / sqrtf((float)TRI_HEAD_DIM), STREAM};
  return p;
}
static void launch(const Impl& f, TriAttnArgs a, __half* out) {
  a.out = out;
  f(a);
  HK(hipGetLastError());
}
static std::vector<__half> fetch(const __half* d, size_t count) {
  std::vector<__half> h(count);
  HK(hipMemcpy(h.data(), d, count * 2, hipMemcpyDeviceToHost));
  return h;
}
static std::vector<int> checkedRows(size_t rows, int k) {
  std::vector<int> r = {0, (int)rows - 1};
  for (int i = 1; i + 1 < k; ++i) r.push_back((int)(rows * i / (k - 1)));
  if (rows > 1) r.push_back(1);
  std::sort(r.begin(), r.end());
  r.erase(std::unique(r.begin(), r.end()), r.end());
  return r;
}
// the fp64 reference at the checked rows, [rows.size()][n][W]
static std::vector<double> reference(const Problem& p, const std::vector<int>& rows) {
  const TriAttnArgs& a = p.args;
  const size_t W = (size_t)a.heads * TRI_HEAD_DIM, count = rows.size() * a.n * W;
  int* dRows; double* dRef;
  HK(hipMalloc(&dRows, rows.size() * sizeof(int))); HK(hipMalloc(&dRef, count * sizeof(double)));
  HK(hipMemcpy(dRows, rows.data(), rows.size() * sizeof(int), hipMemcpyHostToDevice));
  refTriAttnK<<<dim3(a.n, a.heads, rows.size()), REF_THREADS>>>(a.qkvg, a.bias, a.biasStride, a.n, a.heads, (double)a.scale, dRows, dRef);
  HK(hipGetLastError());
  std::vector<double> ref(count);
  HK(hipMemcpy(ref.data(), dRef, count * sizeof(double), hipMemcpyDeviceToHost));
  HK(hipFree(dRows)); HK(hipFree(dRef));
  return ref;
}
static std::vector<__half> gatherRows(const std::vector<__half>& out, const std::vector<int>& rows, size_t perRow) {
  std::vector<__half> g;
  for (int r : rows) g.insert(g.end(), out.begin() + (size_t)r * perRow, out.begin() + (size_t)(r + 1) * perRow);
  return g;
}
static void printErr(const char* what, const ErrStats& s) {
  printf("  %-26s relRMS %.3e  maxAbs %.3e  maxAbs/max|ref| %.3e  cosine %.9f  non-finite %zu of %zu\n", what, s.relRms,
         s.maxAbs, s.maxAbs / s.refMaxAbs, s.cosine, s.nonFinite, s.count);
}
static bool passes(const ErrStats& s) {
  return s.nonFinite == 0 && s.relRms <= TOL_REL_RMS && s.maxAbs <= TOL_MAX_REL * s.refMaxAbs;
}
// Correctness first: the implementation against fp64 on the checked rows, and against the baseline everywhere
static bool check(const Options& o, Problem& p, const Impl& impl) {
  const size_t perRow = (size_t)p.args.n * p.args.heads * TRI_HEAD_DIM;
  launch(impls().at("baseline").first, p.args, p.outBase);
  launch(impl, p.args, p.outImpl);
  HK(hipDeviceSynchronize());
  const std::vector<__half> base = fetch(p.outBase, p.outCount), mine = fetch(p.outImpl, p.outCount);
  launch(impl, p.args, p.outImpl);
  HK(hipDeviceSynchronize());
  const bool deterministic = fetch(p.outImpl, p.outCount) == mine;
  const std::vector<int> rows = checkedRows(p.args.rows, o.checkRows);
  const std::vector<double> ref = reference(p, rows);
  printf("correctness: %zu checked rows (", rows.size());
  for (int r : rows) printf(" %d", r);
  printf(" ) of %zu, every query and head\n", p.args.rows);
  printErr("f16 storage floor", f16Floor(ref));
  const ErrStats baseRef = compareToRef(gatherRows(base, rows, perRow), ref);
  printErr("baseline vs fp64", baseRef);
  const ErrStats vsRef = compareToRef(gatherRows(mine, rows, perRow), ref), vsBase = compareWhole(mine, base);
  printErr((o.impl + " vs fp64").c_str(), vsRef);
  printErr((o.impl + " vs baseline, all rows").c_str(), vsBase);
  printf("  %s repeat run identical: %s\n", o.impl.c_str(), deterministic ? "yes" : "NO");
  const bool ok = passes(vsRef) && vsRef.relRms <= TOL_VS_BASELINE_ERR * baseRef.relRms && vsBase.nonFinite == 0 &&
                  vsBase.relRms <= TOL_VS_BASELINE_REL_RMS;
  printf("CHECK %s: vs fp64 relRMS <= %.1e and <= %.2g x the baseline's (%.3e), maxAbs/max|ref| <= %.1e; vs baseline "
         "relRMS <= %.1e; headroom %.2fx on relRMS\n", ok ? "PASS" : "FAIL", TOL_REL_RMS, TOL_VS_BASELINE_ERR, baseRef.relRms,
         TOL_MAX_REL, TOL_VS_BASELINE_REL_RMS, std::min(TOL_REL_RMS, TOL_VS_BASELINE_ERR * baseRef.relRms) / vsRef.relRms);
  return ok;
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
static void report(const char* name, const Timing& t, const TriAttnArgs& a) {
  const double flop = 4.0 * TRI_HEAD_DIM * a.heads * (double)a.rows * a.n * a.n, med = pct(t.ms, 0.5);
  const double tflops = flop / (med * 1e-3) / 1e12, perDir = med * 1e-3 * a.n / (double)a.rows;
  printf("TIME %-10s n %d rows %zu: median %.3f ms (p10 %.3f, p90 %.3f, min %.3f; %zu launches)  %.1f TFLOP/s = %.2f%% of "
         "%.0f  per direction (n rows) %.3f s\n", name, a.n, a.rows, med, pct(t.ms, 0.1), pct(t.ms, 0.9), pct(t.ms, 0.0),
         t.ms.size(), tflops, 100 * tflops / PEAK_F16_TFLOPS, PEAK_F16_TFLOPS, perDir);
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
  Problem p = makeProblem(o);
  printf("device %s (%s, %d CUs)  n %d  rows %zu  heads %d  D %d  inputs %s  impl %s: %s\n", prop.name, prop.gcnArchName,
         prop.multiProcessorCount, p.args.n, p.args.rows, p.args.heads, TRI_HEAD_DIM,
         o.inputs.empty() ? (o.scales + " random").c_str() : o.inputs.c_str(), o.impl.c_str(), impls().at(o.impl).second);
  if (!check(o, p, impls().at(o.impl).first)) {
    printf("not timed: the correctness check failed\n");
    return 2;
  }
  if (o.time) timeAll(o, p);
  return 0;
}
