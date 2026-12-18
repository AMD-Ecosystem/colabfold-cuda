// Triangle attention for gfx950. A wave keeps 32 queries of one head across the whole key sweep.
#include "tri_attn.h"

namespace {
constexpr int D = TRI_HEAD_DIM;
static_assert(D == 32);
using H4 = _Float16 __attribute__((ext_vector_type(4)));
using H8 = _Float16 __attribute__((ext_vector_type(8)));
using F16 = float __attribute__((ext_vector_type(16)));

// The head and bias strides are multiples of eight halves.
__device__ __forceinline__ H8 load8(const __half* p) {
  H8 x;
  __builtin_memcpy(&x, __builtin_assume_aligned(p, 16), sizeof(x));
  return x;
}

__device__ __forceinline__ F16 mma(H8 a, H8 b, F16 c) {
  return __builtin_amdgcn_mfma_f32_32x32x16_f16(a, b, c, 0, 0, 0);
}

// In K Q^T, lane i + 32*t owns query i and keys 4*t + 8*g + [0,4), g = 0..3.
// Swap key bits 2 and 3 on entry to K: the two groups of eight in the result are now
// contiguous in bias, and already in operand order for the two V^T P multiplies.
struct Tile {
  H8 k[2], v[2], bias[2];
};

template <bool Tail>
__device__ __forceinline__ Tile loadTile(const __half* k, const __half* bias, int W, int remaining) {
  const int i = threadIdx.x % 32, t = threadIdx.x / 32;
  const int key = (i & 19) + (i & 4) * 2 + (i & 8) / 2;
  Tile tile;
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int d = 8 * t + 16 * j;
    tile.k[j] = load8(k + key * 4 * W + d);
    tile.v[j] = !Tail || i < remaining ? load8(k + i * 4 * W + W + d) : H8{};
    tile.bias[j] = !Tail || d < remaining ? load8(bias + d) : H8{};
  }
  return tile;
}

// A transpose read takes four consecutive halves from each lane. In each 16-lane group,
// issuing lane 4*r+c supplies row r to the four destination lanes 4*c+[0,4).
__device__ __forceinline__ H8 readV(const H8* sm, int j) {
  const int lane = threadIdx.x;
  const int row = j * 16 + (lane / 32) * 8 + (lane / 4) % 4;
  const int col = (lane / 16) % 2 * 16 + lane % 4 * 4;
  using Local = __fp16 __attribute__((vector_size(8), address_space(3)));
  auto p = (Local*)sm + (row * D + col) / 4;
  H4 a = __builtin_bit_cast(H4, __builtin_amdgcn_ds_read_tr16_b64_v4f16(p));
  H4 b = __builtin_bit_cast(H4, __builtin_amdgcn_ds_read_tr16_b64_v4f16(p + D));
  return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7);
}

struct Attention {
  H8 q[2];
  F16 out = {};
  float maxScore = -INFINITY, sum = 0;

  template <bool Tail>
  __device__ __forceinline__ void step(Tile tile, H8* sm, float scale, int remaining) {
    const int i = threadIdx.x % 32, t = threadIdx.x / 32;
    sm[i * 4 + t] = tile.v[0];
    sm[i * 4 + t + 2] = tile.v[1];
    __syncthreads();
    H8 v[2] = {readV(sm, 0), readV(sm, 1)};
    __syncthreads();
    F16 s = mma(tile.k[1], q[1], mma(tile.k[0], q[0], F16{}));
    float m = maxScore;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      s[j] = s[j] * scale + (float)tile.bias[j / 8][j % 8];
      if (Tail && t * 8 + j / 8 * 16 + j % 8 >= remaining) s[j] = -INFINITY;
      m = fmaxf(m, s[j]);
    }
    m = fmaxf(m, __shfl_xor(m, 32, 64));
    const float correction = exp2f(maxScore - m);
    maxScore = m;
    out *= correction;
    H8 p[2];
    float total = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      float w = exp2f(s[j] - m);
      total += w;
      p[j / 8][j % 8] = (_Float16)w;
    }
    sum = sum * correction + total;  // both halves use the same max; combine the sums only once
    out = mma(v[1], p[1], mma(v[0], p[0], out));
  }
};

__global__ void __launch_bounds__(64) triangle(TriAttnArgs a) {
  __shared__ H8 sm[32 * D / 8];
  const int i = threadIdx.x % 32, t = threadIdx.x / 32, W = a.heads * D;
  const int h = blockIdx.z % a.heads;
  const size_t row = blockIdx.z / a.heads * gridDim.x + blockIdx.x;
  if (row >= a.rows) return;
  const int query = blockIdx.y * 32 + i;
  const int q = min(query, a.n - 1);
  const __half* src = a.qkvg + row * a.n * 4 * W + h * D;
  const __half* bias = a.bias + ((size_t)h * a.n + q) * a.biasStride;
  const __half* pos = src + (size_t)q * 4 * W;
  Attention attn;
  attn.q[0] = load8(pos + 8 * t);
  attn.q[1] = load8(pos + 8 * t + 16);
  const float scale = a.scale * 1.44269504089f;
  const __half* k = src + W;
  int left = a.n;
  if (left >= 32) {
    Tile tile = loadTile<false>(k, bias, W, left);
    for (; left >= 64; left -= 32) {
      Tile next = loadTile<false>(k + 32 * 4 * W, bias + 32, W, left - 32);
      attn.step<false>(tile, sm, scale, left);
      tile = next;
      k += 32 * 4 * W;
      bias += 32;
    }
    attn.step<false>(tile, sm, scale, left);
    left -= 32;
    k += 32 * 4 * W;
    bias += 32;
  }
  if (left) attn.step<true>(loadTile<true>(k, bias, W, left), sm, scale, left);
  const float inv = 1.f / (attn.sum + __shfl_xor(attn.sum, 32, 64));
  if (query >= a.n) return;
  __half* dst = a.out + (row * a.n + q) * W + h * D;
  #pragma unroll
  for (int j = 0; j < 16; ++j) {
    int d = t * 4 + j / 4 * 8 + j % 4;
    dst[d] = __float2half(attn.out[j] * inv / (1.f + expf(-__half2float(pos[3 * W + d]))));
  }
}
}  // namespace

void triAttnCandidate(const TriAttnArgs& a) {
  constexpr int rowsPerGroup = 16;
  dim3 grid(rowsPerGroup, (a.n + 31) / 32, (a.rows + rowsPerGroup - 1) / rowsPerGroup * a.heads);
  triangle<<<grid, 64, 0, a.stream>>>(a);
}

const char* triAttnCandidateName() { return "gfx950 32x32 transposed attention"; }
