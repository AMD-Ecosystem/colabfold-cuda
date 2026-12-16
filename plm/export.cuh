#pragma once
#include "../af3/src/common.cuh"

// Chain order is the tower's. Offsets (including the end) exclude BOS/EOS.
inline void savePlmRows(const std::string& out, const float* rows, int width, const std::vector<int>& lengths, bool wrapped) {
  std::string base = out.size() > 4 && (out.substr(out.size()-4) == ".pdb" || out.substr(out.size()-4) == ".cif")
    ? out.substr(0, out.size()-4) : out;
  std::vector<float> data, offsets{0};
  for (int n : lengths) {
    auto chain = download(rows + (wrapped ? width : 0), (size_t)n * width);
    data.insert(data.end(), chain.begin(), chain.end());
    rows += (size_t)(n + (wrapped ? 2 : 0)) * width;
    offsets.push_back(offsets.back() + n);
  }
  writeNpy(base + "_plm_embeddings.npy", data, {data.size() / width, (size_t)width});
  if (lengths.size() > 1) writeNpy(base + "_plm_offsets.npy", offsets, {offsets.size()});
}
