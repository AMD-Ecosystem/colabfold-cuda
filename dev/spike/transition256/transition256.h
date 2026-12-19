// The widening half of cf-ef2's 256-channel pair transition (ef2/src/trunk.cuh, transition256 -> transitionUpK), the
// interface a candidate kernel implements. See README.md for the math and the layouts.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>

struct TransUpArgs {
  const float* x;            // [rows][C]: bf16 when pairBf16, else f32 (cf-ef2's pair on AMD GPUs)
  bool pairBf16;
  size_t rows;
  int C;                     // 256
  int I;                     // 1024: W1 is C x 2I
  const float* lnScale;      // [C]
  const float* lnOffset;     // [C]
  const __half* w1;          // [C][2I] f16: columns 0..I-1 the SiLU'd half a, I..2I-1 the linear half b
  __half* gated;             // [rows][I] f16 out: silu(a) * b
  hipStream_t stream;
};

// A candidate: writes gated from x on args.stream, asynchronously. Must write exactly rows x I elements, give the same
// result on every call, and handle any row count. It may cache data derived from the weights, keyed by their address
// (the harness never frees a weight buffer).
void transUpCandidate(const TransUpArgs& args);
const char* transUpCandidateName();
