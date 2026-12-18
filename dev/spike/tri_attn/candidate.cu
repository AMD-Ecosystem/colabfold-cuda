// Triangle attention on gfx950. Each of four waves keeps 32 queries of one head for the whole key sweep.
#include "tri_attn.h"
#include <algorithm>

namespace {
constexpr int D = TRI_HEAD_DIM, KEYS = 32, QUERIES = 128, THREADS = 256;
constexpr int ROW_GROUP = 24;
constexpr float LOG2E = 1.4426950408889634f;
static_assert(D == 32 && THREADS * 8 == 2 * KEYS * D);
using H4 = _Float16 __attribute__((ext_vector_type(4)));
using H8 = _Float16 __attribute__((ext_vector_type(8)));
using Acc = float __attribute__((ext_vector_type(16)));

__device__ __forceinline__ H8 load8(const __half* p) {
  H8 x;
  __builtin_memcpy(&x, __builtin_assume_aligned(p, 16), sizeof(x));
  return x;
}

__device__ __forceinline__ Acc mma(H8 a, H8 b, Acc c) {
  return __builtin_amdgcn_mfma_f32_32x32x16_f16(a, b, c, 0, 0, 0);
}

struct Tile {
  H8 kv, bias[2];
};

// The first two waves fetch K, the other two V. Bias is per query and goes straight to registers.
template <bool Tail>
__device__ __forceinline__ Tile loadTile(const __half* k, const __half* bias, int W, int left) {
  const int key = threadIdx.x / 4 % KEYS;
  const int offset = 4 * W * key + W * (threadIdx.x / 128) + 8 * (threadIdx.x % 4);
  Tile tile;
  tile.kv = !Tail || key < left ? load8(k + offset) : H8{};
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int d = 8 * (threadIdx.x / 32 % 2) + 16 * j;
    // biasStride rounds up to eight halves, so a valid first element permits a vector load.
    tile.bias[j] = !Tail || d < left ? load8(bias + d) : H8{};
  }
  return tile;
}

// Transpose one 16-key slice of V into the left operand of V^T P. In each 16-lane group,
// issuing lane 4*r+c supplies row r to the four destination lanes 4*c+[0,4).
__device__ __forceinline__ H8 readV(H8* sm, int j) {
  const int lane = threadIdx.x % 64;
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
  Acc out = {};
  float maxScore = -INFINITY, sum = 0;

  template <bool Tail>
  __device__ __forceinline__ void step(Tile tile, H8* sm, float scale, int left) {
    // Alternate LDS buffers. The next tile's barrier protects the current tile's reads from reuse.
    sm += (left / KEYS % 2) * THREADS;
    sm[threadIdx.x] = tile.kv;
    __syncthreads();
    const int i = threadIdx.x % 32, t = threadIdx.x / 32 % 2;
    // K Q^T puts query i, key indices 4*t + 8*g + [0,4) in lane i+32*t. Swap key bits 2 and 3
    // in K so these are two contiguous runs of eight, in both bias and the right operand of V^T P.
    const int key = (i & 0b10011) | ((i & 4) << 1) | ((i & 8) >> 1);
    const H8* k = sm + key * 4 + t;
    Acc s = mma(k[2], q[1], mma(k[0], q[0], Acc{}));
    float m = maxScore;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      s[j] = s[j] * scale + (float)tile.bias[j / 8][j % 8];
      if (Tail && t * 8 + j / 8 * 16 + j % 8 >= left) s[j] = -INFINITY;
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
    sum = sum * correction + total;  // common max, so the two lanes' sums need combining only at the end
    H8* v = sm + KEYS * D / 8;
    out = mma(readV(v, 1), p[1], mma(readV(v, 0), p[0], out));
  }
};

__global__ void __launch_bounds__(THREADS, 4) triangle(TriAttnArgs a, size_t firstRow) {
  __shared__ H8 sm[2 * THREADS];
  const int i = threadIdx.x % 32, t = threadIdx.x / 32 % 2, W = a.heads * D;
  const int h = blockIdx.z % a.heads;
  const size_t row = firstRow + (blockIdx.z / a.heads) * gridDim.x + blockIdx.x;
  if (row >= a.rows) return;
  const int query = blockIdx.y * QUERIES + threadIdx.x / 64 * 32 + i;
  const int q = min(query, a.n - 1);  // inactive queries still participate in all barriers and MFMAs
  const __half* src = a.qkvg + row * a.n * 4 * W + h * D;
  const __half* bias = a.bias + ((size_t)h * a.n + q) * a.biasStride;
  const __half* pos = src + (size_t)q * 4 * W;
  Attention attn;
  attn.q[0] = load8(pos + 8 * t);
  attn.q[1] = load8(pos + 8 * t + 16);
  const float scale = a.scale * LOG2E;
  const __half* k = src + W;
  const int stride = KEYS * 4 * W;
  int left = a.n;
  if (left >= KEYS) {
    Tile tile = loadTile<false>(k, bias, W, left);
    for (; left >= 2 * KEYS; left -= KEYS) {
      k += stride;
      bias += KEYS;
      Tile next = loadTile<false>(k, bias, W, left - KEYS);
      attn.step<false>(tile, sm, scale, left);
      tile = next;
    }
    attn.step<false>(tile, sm, scale, left);
    left -= KEYS;
    k += stride;
    bias += KEYS;
  }
  if (left) attn.step<true>(loadTile<true>(k, bias, W, left), sm, scale, left);
  const float inv = 1.f / (attn.sum + __shfl_xor(attn.sum, 32, 64));
  if (query >= a.n) return;
  __half* dst = a.out + (row * a.n + q) * W + h * D;
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int d = t * 4 + g * 8;
    H4 gate, result;
    __builtin_memcpy(&gate, __builtin_assume_aligned(pos + 3 * W + d, 8), sizeof(gate));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float sigmoid = __builtin_amdgcn_rcpf(1.f + exp2f(-LOG2E * (float)gate[j]));
      result[j] = (_Float16)(attn.out[4 * g + j] * inv * sigmoid);
    }
    __builtin_memcpy(__builtin_assume_aligned(dst + d, 8), &result, sizeof(result));
  }
}
}  // namespace

void triAttnCandidate(const TriAttnArgs& a) {
  // Nearby blocks reuse the same bias across rows and the same K,V across query tiles.
  const size_t rowsPerLaunch = (65535 / a.heads) * ROW_GROUP;  // grid.z limit
  for (size_t first = 0; first < a.rows; first += rowsPerLaunch) {
    const size_t rows = std::min(a.rows - first, rowsPerLaunch);
    dim3 grid(ROW_GROUP, (a.n + QUERIES - 1) / QUERIES, (rows + ROW_GROUP - 1) / ROW_GROUP * a.heads);
    triangle<<<grid, THREADS, 0, a.stream>>>(a, first);
  }
}

const char* triAttnCandidateName() { return "gfx950 transposed 128x32 attention"; }
