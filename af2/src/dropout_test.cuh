// Compiled only by bash build.sh af2 --define=AF2_DROPOUT_TEST.
#pragma once
namespace af2drop {

// Test build only. Either replay an oracle's Bernoulli draws, or save the
// native masks for the seed, graph and resident-state checks. File order is
// extra, main, templates, each [block, site, residue, channel].
inline void probe(const std::string& out, int pass, Masks extra, Masks main, Masks tmpl) {
  const char* dir = getenv("AF2_TEST_MASKS");
  if (!dir && !getenv("AF2_TEST_DUMP")) return;
  std::string path = (dir ? std::string(dir) + "/" : out + ".") + "masks-" + std::to_string(pass) + ".bin";
  size_t bytes = 0;
  for (auto m : {extra, main, tmpl}) bytes += m.stride() * m.count;
  std::vector<unsigned char> buf(bytes);
  if (dir) {
    std::ifstream f(path, std::ios::binary);
    if (!f.read((char*)buf.data(), bytes) || f.peek() != EOF || *std::max_element(buf.begin(), buf.end()) > 1) {
      fprintf(stderr, "invalid dropout masks: %s\n", path.c_str());
      lfExit(1);
    }
  }
  size_t offset = 0;
  for (auto m : {extra, main, tmpl}) if (m.data) {
    size_t n = m.stride() * m.count;
    if (dir) CK(cudaMemcpyAsync(m.data, buf.data() + offset, n, cudaMemcpyHostToDevice, STREAM));
    else CK(cudaMemcpyAsync(buf.data() + offset, m.data, n, cudaMemcpyDeviceToHost, STREAM));
    offset += n;
  }
  CK(cudaStreamSynchronize(STREAM));
  if (!dir && !std::ofstream(path, std::ios::binary).write((char*)buf.data(), bytes)) {
    fprintf(stderr, "could not save dropout masks: %s\n", path.c_str());
    lfExit(1);
  }
}

// Deliberately non-square MSA and non-constant updates. Check broadcast,
// inverse keep probability and residual placement against independent host
// arithmetic (including all axes of the two triangle orientations).
inline int unitTest() {
  constexpr int L = 5, C = 64;
  unsigned char keep[L * C];
  for (int k = 0; k < L * C; ++k) keep[k] = (k % 3 != 1);
  auto mask = upload(keep, L * C);
  for (Site site : {Outgoing, Incoming, Starting, Ending, MsaRow}) {
    int rows = site == MsaRow ? 3 : L, n = rows * L * C;
    std::vector<float> x(n), update(n);
    for (int i = 0; i < n; ++i) { x[i] = i % 11 - 5; update[i] = i % 17 + 1; }
    float* u = upload(update.data(), n);
    for (bool enabled : {false, true}) {
      float* d = upload(x.data(), n);
      residual(d, rows, L, C, enabled ? mask : nullptr, site, false, false, [&](float* dst) {
        addK2<<<blocks(n / 4), 256, 0, STREAM>>>(dst, u, n);
      });
      auto got = download(d, n);
      CK(lfFree(d));
      for (int a = 0; a < rows; ++a) for (int b = 0; b < L; ++b) for (int c = 0; c < C; ++c) {
        int i = (a * L + b) * C + c;
        int k = (site == Ending ? a : b) * C + c;
        double rate = site == MsaRow ? .15 : .25;
        double want = x[i] + (enabled ? keep[k] * update[i] / (1 - rate) : update[i]);
        if (!(std::abs(got[i] - want) < 4e-6)) {
          fprintf(stderr, "dropout site %d at %d: got %g, expected %g\n", (int)site, i, got[i], want);
          return 1;
        }
      }
    }
    CK(lfFree(u));
  }
  // A kept unit update exposes the reciprocal used by XLA in the
  // update's own dtype. In BF16, for example, .85 becomes .8515625.
  auto check16 = [&](auto tag, Site site, float expected) {
    using T = decltype(tag);
    T values[4] = {T(1.f), T(2.f), T(-1.f), T(0.f)};
    T* u = upload(values, 4);
    T* x = dallocT<T>(4);
    CK(cudaMemsetAsync(x, 0, sizeof(values), STREAM));
    constexpr bool bf = std::is_same_v<T, __nv_bfloat16>;
    residual(reinterpret_cast<float*>(x), 1, 1, 4, mask, site, bf, !bf, [&](float* dst) {
      CK(cudaMemcpyAsync(dst, u, sizeof(values), cudaMemcpyDeviceToDevice, STREAM));
    });
    CK(cudaMemcpyAsync(values, x, sizeof(values), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    CK(lfFree(x)); CK(lfFree(u));
    return float(values[0]) == expected && float(values[1]) == 0.f && float(values[2]) == -expected;
  };
  if (!check16(__nv_bfloat16{}, MsaRow, 1.171875f) || !check16(__nv_bfloat16{}, Starting, 1.3359375f) ||
      !check16(half{}, MsaRow, 1.1767578125f)) {
    fprintf(stderr, "incorrect 16-bit dropout scaling\n");
    return 1;
  }
  CK(lfFree(mask));
  printf("dropout residual checks passed\n");
  return 0;
}

}  // namespace af2drop
