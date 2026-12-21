// The triangle multiplication's outgoing contraction in the incoming one's GEMM layout (mfmatri's PlaneT): checks and
// timing against the plain layout, on gfx950.
//
//   check [--n=816,1208,...] [--time] [--iters=I] [--rounds=R] [--seed=S]
//
// For each n:
//   1. the input stage, biased (cf-af2's) on an f32 pair and unbiased (cf-af3's) on f32 and bf16 pairs, with and
//      without a random mask, run with Plane and with PlaneT: PlaneT's a and b must be the bitwise transposes of
//      Plane's in every channel (zero in the padding), and t2 bitwise identical in the real rows;
//   2. the outgoing contraction, the plain TN GEMM on Plane's operands against the NT GEMM on PlaneT's: relative RMS
//      and largest difference between the products, each against an fp64 reference on sampled entries, and the NT
//      product bitwise identical on a second run.
// With --time, the input stage (Plane, PlaneT) and the two contractions, interleaved, median ms.
#include "../../../af3/src/flash.cuh"
#include "../../../af3/src/fusedtriangle.cuh"
#include "../../../af3/src/trimul_mfma.cuh"
#include "../../../af3/src/tricontract.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>

constexpr int CH = 128;
constexpr double TOL_VS_PLAIN_REL_RMS = 1e-2;     // NT product against TN product
constexpr double TOL_REF_ERR_RATIO = 1.05;        // NT's error vs fp64 at most this times TN's (+ the floor below)
constexpr double REF_ERR_FLOOR = 2e-3;            // bf16's storage floor is ~1.1e-3 relative RMS
constexpr int REF_CHANNELS = 4, REF_SAMPLES = 4096;

#define HKC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(1); } } while (0)

struct Opt {
  std::vector<int> ns = {816, 1208};
  bool time = false;
  int iters = 10, rounds = 5;
  uint64_t seed = 1;
};

template <class T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t count) : n(count) { HKC(hipMalloc(&p, std::max<size_t>(count, 1) * sizeof(T))); }
  ~Dev() { (void)hipFree(p); }
  Dev(const Dev&) = delete;
  std::vector<T> get() const {
    std::vector<T> h(n);
    HKC(hipMemcpy(h.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return h;
  }
  void put(const std::vector<T>& h) { HKC(hipMemcpy(p, h.data(), n * sizeof(T), hipMemcpyHostToDevice)); }
};

static uint16_t bits16(const void* p) { uint16_t v; memcpy(&v, p, 2); return v; }
static double bf16ToD(uint16_t v) { uint32_t w = (uint32_t)v << 16; float f; memcpy(&f, &w, 4); return f; }

struct Problem {
  int n, np;
  size_t cs;
  std::vector<float> pair, mask, lnS, lnO, bias;
  std::vector<__half> wpg, wg;
};
static Problem makeProblem(int n, uint64_t seed) {
  Problem p;
  p.n = n; p.np = (n + 7) / 8 * 8; p.cs = (size_t)p.np * p.np;
  std::mt19937_64 rng(seed * 1000003 + n);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> ud(0.f, 1.f);
  p.pair.resize((size_t)n * n * CH);
  for (auto& v : p.pair) v = 2.f * nd(rng) + 0.3f;
  p.mask.resize((size_t)n * n);
  for (auto& v : p.mask) v = ud(rng) < 0.1f ? 0.f : 1.f;
  p.lnS.resize(CH); p.lnO.resize(CH);
  for (int c = 0; c < CH; ++c) { p.lnS[c] = 1.f + 0.2f * nd(rng); p.lnO[c] = 0.1f * nd(rng); }
  const float ws = 1.f / std::sqrt((float)CH);
  p.wpg.resize((size_t)CH * 4 * CH); p.wg.resize((size_t)CH * CH);
  for (auto& v : p.wpg) v = __float2half(ws * nd(rng));
  for (auto& v : p.wg) v = __float2half(ws * nd(rng));
  p.bias.resize(5 * CH);
  for (auto& v : p.bias) v = 0.5f * nd(rng);
  return p;
}

struct Outs {
  Dev<__hip_bfloat16> a, b;
  Dev<__half> t2;
  explicit Outs(size_t cs) : a(cs * CH), b(cs * CH), t2(cs * CH) {}
  void poison() {
    HKC(hipMemset(a.p, 0xff, a.n * 2)); HKC(hipMemset(b.p, 0xff, b.n * 2)); HKC(hipMemset(t2.p, 0xff, t2.n * 2));
  }
};

enum class Form { Biased, PlainF32, PlainBf16 };
static const char* formName(Form f) {
  return f == Form::Biased ? "biased f32 pair (af2)" : f == Form::PlainF32 ? "plain f32 pair (af3)" : "plain bf16 pair (af3)";
}

struct Inputs {
  Dev<float> pair, mask, lnS, lnO, bias;
  Dev<__hip_bfloat16> pair16;
  Dev<__half> wpg, wg;
  explicit Inputs(const Problem& p)
      : pair(p.pair.size()), mask(p.mask.size()), lnS(CH), lnO(CH), bias(5 * CH), pair16(p.pair.size()),
        wpg(p.wpg.size()), wg(p.wg.size()) {
    pair.put(p.pair); mask.put(p.mask); lnS.put(p.lnS); lnO.put(p.lnO); bias.put(p.bias);
    wpg.put(p.wpg); wg.put(p.wg);
    std::vector<__hip_bfloat16> h(p.pair.size());
    for (size_t i = 0; i < h.size(); ++i) h[i] = __float2bfloat16(p.pair[i]);
    pair16.put(h);
  }
};

static void runIn(const Problem& p, const Inputs& in, Form f, bool masked, bool tr, Outs& o) {
  const float* m = masked ? in.mask.p : nullptr;
  bool ok;
  if (f == Form::Biased)
    ok = mfmatri::triInRunBiased(in.pair.p, m, in.lnS.p, in.lnO.p, in.wpg.p, in.wg.p, in.bias.p, o.a.p, o.b.p, o.t2.p, p.n,
                                 p.np, p.cs, tr);
  else
    ok = mfmatri::triInRun(f == Form::PlainBf16 ? reinterpret_cast<const float*>(in.pair16.p) : in.pair.p,
                           f == Form::PlainBf16, m, in.lnS.p, in.lnO.p, in.wpg.p, in.wg.p, o.a.p, o.b.p, o.t2.p, p.n,
                           p.np, p.cs, tr);
  if (!ok) { fprintf(stderr, "the input stage refused n %d\n", p.n); exit(1); }
  HKC(hipGetLastError());
}

// PlaneT's a, b: the transposes of Plane's (zero padding included); t2 identical in the real rows
static bool checkTransposed(const Problem& p, const Outs& o0, const Outs& o1) {
  const auto a0 = o0.a.get(), a1 = o1.a.get(), b0 = o0.b.get(), b1 = o1.b.get();
  const auto t0 = o0.t2.get(), t1 = o1.t2.get();
  size_t bad = 0, badPad = 0, badT2 = 0;
  for (int c = 0; c < CH; ++c)
    for (int i = 0; i < p.np; ++i)
      for (int j = 0; j < p.np; ++j) {
        const size_t x = (size_t)c * p.cs + (size_t)i * p.np + j, y = (size_t)c * p.cs + (size_t)j * p.np + i;
        if (bits16(&a1[y]) != bits16(&a0[x]) || bits16(&b1[y]) != bits16(&b0[x])) ++bad;
        if ((i >= p.n || j >= p.n) && (bits16(&a1[y]) != 0 || bits16(&b1[y]) != 0)) ++badPad;
      }
  for (int i = 0; i < p.n; ++i)
    for (int j = 0; j < p.n; ++j) {
      const size_t r = ((size_t)i * p.np + j) * CH;
      if (memcmp(&t0[r], &t1[r], CH * sizeof(__half))) ++badT2;
    }
  printf("    transposed a/b mismatches %zu, nonzero padding %zu, t2 rows differing %zu\n", bad, badPad, badT2);
  return bad == 0 && badPad == 0 && badT2 == 0;
}

static double sq(double v) { return v * v; }

// TN on Plane's operands against NT on PlaneT's
static bool checkContraction(const Problem& p, const Outs& o0, const Outs& o1) {
  Dev<__hip_bfloat16> p0(p.cs * CH), p1(p.cs * CH);
  triContractBf16(true, p.np, p.cs, CH, 1.f, o0.a.p, o0.b.p, p0.p);
  triContractBf16(false, p.np, p.cs, CH, 1.f, o1.b.p, o1.a.p, p1.p);
  HKC(hipStreamSynchronize(STREAM));
  const auto h0 = p0.get(), h1 = p1.get();
  triContractBf16(false, p.np, p.cs, CH, 1.f, o1.b.p, o1.a.p, p1.p);
  HKC(hipStreamSynchronize(STREAM));
  const bool repeat = !memcmp(h1.data(), p1.get().data(), h1.size() * 2);
  double num = 0, den = 0, maxd = 0, maxv = 0;
  size_t nonfinite = 0;
  for (int c = 0; c < CH; ++c)
    for (int i = 0; i < p.n; ++i)
      for (int j = 0; j < p.n; ++j) {
        const size_t x = (size_t)c * p.cs + (size_t)i * p.np + j;
        const double v0 = bf16ToD(bits16(&h0[x])), v1 = bf16ToD(bits16(&h1[x]));
        if (!std::isfinite(v1)) ++nonfinite;
        num += sq(v1 - v0); den += sq(v0);
        maxd = std::max(maxd, std::fabs(v1 - v0)); maxv = std::max(maxv, std::fabs(v0));
      }
  const double rel = std::sqrt(num / std::max(den, 1e-300));
  // fp64 reference on sampled entries: p[c][i][j] = sum_k a[c][i][k] b[c][j][k] (Plane's operands)
  const auto a = o0.a.get(), b = o0.b.get();
  std::mt19937_64 rng(7);
  double e0 = 0, e1 = 0, r2 = 0;
  for (int s = 0; s < REF_CHANNELS * REF_SAMPLES; ++s) {
    const int c = (int)(s / REF_SAMPLES * (CH / REF_CHANNELS)), i = (int)(rng() % p.n), j = (int)(rng() % p.n);
    double ref = 0;
    for (int k = 0; k < p.n; ++k)
      ref += bf16ToD(bits16(&a[(size_t)c * p.cs + (size_t)i * p.np + k])) * bf16ToD(bits16(&b[(size_t)c * p.cs + (size_t)j * p.np + k]));
    const size_t x = (size_t)c * p.cs + (size_t)i * p.np + j;
    e0 += sq(bf16ToD(bits16(&h0[x])) - ref); e1 += sq(bf16ToD(bits16(&h1[x])) - ref); r2 += sq(ref);
  }
  const double err0 = std::sqrt(e0 / std::max(r2, 1e-300)), err1 = std::sqrt(e1 / std::max(r2, 1e-300));
  const bool ok = repeat && nonfinite == 0 && rel <= TOL_VS_PLAIN_REL_RMS &&
                  err1 <= std::max(TOL_REF_ERR_RATIO * err0, REF_ERR_FLOOR);
  printf("    contraction NT vs TN: relRMS %.3e, max |diff| %.3e of max |p| %.3e; vs fp64 (sampled) TN %.3e NT %.3e "
         "(%.4fx); repeat %s; non-finite %zu -> %s\n",
         rel, maxd, maxv, err0, err1, err1 / std::max(err0, 1e-300), repeat ? "identical" : "DIFFERS", nonfinite,
         ok ? "ok" : "FAIL");
  return ok;
}

static float median(std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

static void timeAll(const Opt& o, const Problem& p, const Inputs& in, Outs& o0, Outs& o1) {
  Dev<__hip_bfloat16> prod(p.cs * CH);
  const char* names[4] = {"input stage, Plane (biased)", "input stage, PlaneT (biased)",
                          "contraction TN (outgoing, plain)", "contraction NT (outgoing, PlaneT operands)"};
  auto run = [&](int which) {
    switch (which) {
      case 0: runIn(p, in, Form::Biased, false, false, o0); break;
      case 1: runIn(p, in, Form::Biased, false, true, o1); break;
      case 2: triContractBf16(true, p.np, p.cs, CH, 1.f, o0.a.p, o0.b.p, prod.p); break;
      default: triContractBf16(false, p.np, p.cs, CH, 1.f, o1.b.p, o1.a.p, prod.p); break;
    }
  };
  std::vector<float> ms[4];
  hipEvent_t e0, e1;
  HKC(hipEventCreate(&e0)); HKC(hipEventCreate(&e1));
  for (int w = 0; w < 4; ++w) for (int k = 0; k < 3; ++k) run(w);
  for (int r = 0; r < o.rounds; ++r)
    for (int w = 0; w < 4; ++w) {
      HKC(hipEventRecord(e0, STREAM));
      for (int k = 0; k < o.iters; ++k) run(w);
      HKC(hipEventRecord(e1, STREAM));
      HKC(hipEventSynchronize(e1));
      float t; HKC(hipEventElapsedTime(&t, e0, e1));
      ms[w].push_back(t / o.iters);
    }
  printf("  timing n %d (median of %d rounds of %d, ms a call):\n", p.n, o.rounds, o.iters);
  for (int w = 0; w < 4; ++w) printf("    %-44s %8.3f\n", names[w], median(ms[w]));
  printf("    in+contraction: plain %.3f, PlaneT %.3f (%.1f%% of plain)\n", median(ms[0]) + median(ms[2]),
         median(ms[1]) + median(ms[3]), 100.0 * (median(ms[1]) + median(ms[3])) / (median(ms[0]) + median(ms[2])));
}

static Opt parse(int argc, char** argv) {
  Opt o;
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    if (s.rfind("--n=", 0) == 0) {
      o.ns.clear();
      size_t pos = 4;
      while (pos <= s.size()) {
        size_t e = s.find(',', pos);
        if (e == std::string::npos) e = s.size();
        o.ns.push_back(std::stoi(s.substr(pos, e - pos)));
        pos = e + 1;
      }
    } else if (s == "--time") o.time = true;
    else if (s.rfind("--iters=", 0) == 0) o.iters = std::stoi(s.substr(8));
    else if (s.rfind("--rounds=", 0) == 0) o.rounds = std::stoi(s.substr(9));
    else if (s.rfind("--seed=", 0) == 0) o.seed = std::stoull(s.substr(7));
    else { fprintf(stderr, "check [--n=N,N...] [--time] [--iters=I] [--rounds=R] [--seed=S]\n"); exit(1); }
  }
  return o;
}

int main(int argc, char** argv) {
  const Opt o = parse(argc, argv);
  hipDeviceProp_t prop;
  HKC(hipGetDeviceProperties(&prop, 0));
  printf("device %s (%s)\n", prop.name, prop.gcnArchName);
  if (!mfmatri::triInReady()) { fprintf(stderr, "not a gfx950: the matrix-core input stage does not run here\n"); return 1; }
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  bool all = true;
  for (int n : o.ns) {
    const Problem p = makeProblem(n, o.seed);
    const Inputs in(p);
    Outs o0(p.cs), o1(p.cs);
    printf("n %d (np %d)\n", n, p.np);
    for (Form f : {Form::Biased, Form::PlainF32, Form::PlainBf16})
      for (bool masked : {false, true}) {
        o0.poison(); o1.poison();
        runIn(p, in, f, masked, false, o0);
        runIn(p, in, f, masked, true, o1);
        HKC(hipStreamSynchronize(STREAM));
        printf("  %s, %s\n", formName(f), masked ? "random mask" : "no mask");
        bool ok = checkTransposed(p, o0, o1);
        if (f == Form::Biased || masked) ok = checkContraction(p, o0, o1) && ok;
        all = all && ok;
      }
    if (o.time) timeAll(o, p, in, o0, o1);
  }
  printf("%s\n", all ? "ALL OK" : "FAILED");
  return all ? 0 : 2;
}
