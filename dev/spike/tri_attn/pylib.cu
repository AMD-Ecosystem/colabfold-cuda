// The baseline kernel, the input generator and the fp64 reference as a shared library, for of3_compare.py to call
// from Python on torch's buffers and stream (C entry points; each returns a hipError_t).
#include "../../../af3/src/flash.cuh"
#include "reference.cuh"

extern "C" {

int triBaseline(const void* qkvg, const void* bias, int biasStride, void* out, int n, int heads, size_t rows, float scale,
                void* stream) {
  STREAM = (hipStream_t)stream;
  flashGrid<half>((const half*)qkvg, (const half*)bias, biasStride, nullptr, (half*)out, n, heads, TRI_HEAD_DIM, 0, rows,
                  false, scale);
  return (int)hipGetLastError();
}

int triFill(void* qkvg, size_t qCount, void* bias, size_t bCount, int n, int heads, int biasStride, float sq, float sk,
            float sv, float sg, float sb, unsigned long long seed, void* stream) {
  const hipStream_t s = (hipStream_t)stream;
  fillQkvgK<<<4096, 256, 0, s>>>((__half*)qkvg, qCount, heads * TRI_HEAD_DIM, InputScales{sq, sk, sv, sg, sb}, seed);
  fillBiasK<<<4096, 256, 0, s>>>((__half*)bias, bCount, n, biasStride, sb, seed * 7919 + 1);
  return (int)hipGetLastError();
}

// ref: [nChecked][n][W] fp64 for the rows in rowsChecked (device ints), as bench's correctness check
int triReference(const void* qkvg, const void* bias, int biasStride, int n, int heads, double scale, const int* rowsChecked,
                 int nChecked, double* ref, void* stream) {
  refTriAttnK<<<dim3(n, heads, nChecked), REF_THREADS, 0, (hipStream_t)stream>>>(
      (const __half*)qkvg, (const __half*)bias, biasStride, n, heads, scale, rowsChecked, ref);
  return (int)hipGetLastError();
}

}  // extern "C"
