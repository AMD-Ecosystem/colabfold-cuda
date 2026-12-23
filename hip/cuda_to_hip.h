// The CUDA names this code uses, on HIP (AMD GPUs, ROCm). A ROCm build (build.sh) includes this header ahead of every
// unit, before a source's own macros (af2.cu's printf), and puts hip/shim/ on the include path, where cuda_runtime.h,
// cublasLt.h, ... are this header: the sources keep their CUDA spelling and the CUDA build never sees any of it.
#pragma once
#if !defined(__HIPCC_RTC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_cooperative_groups.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>
#endif

// ---------------------------------------------------------------- runtime, hipBLAS and hipBLASLt: one name for one
#define CUBLASLT_EPILOGUE_BIAS HIPBLASLT_EPILOGUE_BIAS
#define CUBLASLT_EPILOGUE_DEFAULT HIPBLASLT_EPILOGUE_DEFAULT
#define CUBLASLT_EPILOGUE_RELU HIPBLASLT_EPILOGUE_RELU
#define CUBLASLT_EPILOGUE_RELU_BIAS HIPBLASLT_EPILOGUE_RELU_BIAS
#define CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE
#define CUBLASLT_MATMUL_DESC_BIAS_POINTER HIPBLASLT_MATMUL_DESC_BIAS_POINTER
#define CUBLASLT_MATMUL_DESC_EPILOGUE HIPBLASLT_MATMUL_DESC_EPILOGUE
#define CUBLASLT_MATMUL_DESC_TRANSA HIPBLASLT_MATMUL_DESC_TRANSA
#define CUBLASLT_MATMUL_DESC_TRANSB HIPBLASLT_MATMUL_DESC_TRANSB
#define CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
#define CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT
#define CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_32F_FAST_TF32 HIPBLAS_COMPUTE_32F    // (hipBLAS exposes no TF32 mode: f32, slower and more accurate)
#define CUBLAS_COMPUTE_32F_FAST_16F HIPBLAS_COMPUTE_32F     // (the same: an f32 GEMM stays f32)
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP HIPBLAS_GEMM_DEFAULT
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_TF32_TENSOR_OP_MATH HIPBLAS_DEFAULT_MATH
#define CUBLAS_PEDANTIC_MATH HIPBLAS_DEFAULT_MATH     // (rocBLAS's f32 GEMM is f32 unless asked otherwise)
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_32F HIP_R_32F
#define CUDA_R_8F_E4M3 (lfE4m3Fnuz() ? HIP_R_8F_E4M3_FNUZ : HIP_R_8F_E4M3)
#define cublasCreate lfBlasCreate
#define cublasDestroy lfBlasDestroy
#define cublasGemmEx lfBlasGemmEx
#define cublasComputeType_t hipblasComputeType_t
#define cublasGemmBatchedEx lfBlasGemmBatchedEx
#define cublasGemmStridedBatchedEx lfBlasGemmStridedBatchedEx
#define cublasHandle_t hipblasHandle_t
#define cublasLtCreate hipblasLtCreate
#define cublasLtEpilogue_t hipblasLtEpilogue_t
#define cublasLtHandle_t hipblasLtHandle_t
#define cublasLtMatmul hipblasLtMatmul
#define cublasLtMatmulAlgoGetHeuristic hipblasLtMatmulAlgoGetHeuristic
#define cublasLtMatmulAlgo_t hipblasLtMatmulAlgo_t
#define cublasLtMatmulDescCreate hipblasLtMatmulDescCreate
#define cublasLtMatmulDescDestroy hipblasLtMatmulDescDestroy
#define cublasLtMatmulDesc_t hipblasLtMatmulDesc_t
#define cublasLtMatmulHeuristicResult_t hipblasLtMatmulHeuristicResult_t
#define cublasLtMatmulPreferenceCreate hipblasLtMatmulPreferenceCreate
#define cublasLtMatmulPreferenceDestroy hipblasLtMatmulPreferenceDestroy
#define cublasLtMatmulPreference_t hipblasLtMatmulPreference_t
#define cublasLtMatrixLayoutCreate hipblasLtMatrixLayoutCreate
#define cublasLtMatrixLayoutDestroy hipblasLtMatrixLayoutDestroy
#define cublasLtMatrixLayoutSetAttribute hipblasLtMatrixLayoutSetAttribute
#define cublasLtMatrixLayout_t hipblasLtMatrixLayout_t
#define cublasOperation_t hipblasOperation_t
#define cublasSetMathMode lfBlasSetMathMode
#define cublasSetStream lfBlasSetStream
#define cublasSetWorkspace lfBlasSetWorkspace
#define cublasSgemm lfBlasSgemm
#define cublasSgemmStridedBatched lfBlasSgemmStridedBatched
#define cublasSscal hipblasSscal
#define cublasStatus_t hipblasStatus_t
#define cudaDataType hipDataType
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDevAttrL2CacheSize hipDeviceAttributeL2CacheSize
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
#define cudaDevAttrMaxSharedMemoryPerMultiprocessor hipDeviceAttributeMaxSharedMemoryPerMultiprocessor
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDriverEntryPointQueryResult hipDriverEntryPointQueryResult
#define cudaDriverEntryPointSuccess hipDriverEntryPointSuccess
#define cudaEnableDefault hipEnableDefault
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaError_t hipError_t
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEvent_t hipEvent_t
#define cudaFree hipFree
#define cudaFreeAsync hipFreeAsync
#define cudaFreeHost hipHostFree
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributes hipFuncAttributes
#define cudaGetDevice hipGetDevice
#define cudaGetDriverEntryPoint hipGetDriverEntryPoint
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaGetSymbolAddress hipGetSymbolAddress
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphExec_t hipGraphExec_t
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraph_t hipGraph_t
#define cudaHostAlloc hipHostAlloc
#define cudaHostAllocDefault hipHostAllocDefault
#define cudaHostAllocMapped hipHostAllocMapped
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaHostRegister hipHostRegister
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaIpcCloseMemHandle hipIpcCloseMemHandle
#define cudaIpcGetMemHandle hipIpcGetMemHandle
#define cudaIpcMemHandle_t hipIpcMemHandle_t
#define cudaIpcMemLazyEnablePeerAccess hipIpcMemLazyEnablePeerAccess
#define cudaIpcOpenMemHandle hipIpcOpenMemHandle
#define cudaMalloc hipMalloc
#define cudaMallocFromPoolAsync hipMallocFromPoolAsync
#define cudaMallocHost hipHostMalloc
#define cudaMemAllocationTypePinned hipMemAllocationTypePinned
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemLocationTypeDevice hipMemLocationTypeDevice
#define cudaMemPoolAttrReleaseThreshold hipMemPoolAttrReleaseThreshold
#define cudaMemPoolAttrReservedMemCurrent hipMemPoolAttrReservedMemCurrent
#define cudaMemPoolAttrUsedMemCurrent hipMemPoolAttrUsedMemCurrent
#define cudaMemPoolCreate hipMemPoolCreate
#define cudaMemPoolGetAttribute hipMemPoolGetAttribute
#define cudaMemPoolProps hipMemPoolProps
#define cudaMemPoolSetAttribute hipMemPoolSetAttribute
#define cudaMemPoolTrimTo hipMemPoolTrimTo
#define cudaMemPool_t hipMemPool_t
#define cudaMemcpy hipMemcpy
#define cudaMemcpy2D hipMemcpy2D
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyKind hipMemcpyKind
#define cudaMemset hipMemset
#define cudaMemset2DAsync hipMemset2DAsync
#define cudaMemsetAsync hipMemsetAsync
#define cudaSetDevice hipSetDevice
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamPerThread hipStreamPerThread
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStream_t hipStream_t
#define cudaSuccess hipSuccess

// A kernel is named by a function (a template's instance, whose commas a macro argument would split), and CUDA 12's
// graph instantiation takes flags
template <class F> inline hipError_t cudaFuncGetAttributes(hipFuncAttributes* a, F fn) {
  return hipFuncGetAttributes(a, reinterpret_cast<const void*>(fn));
}
template <class F> inline hipError_t cudaFuncSetAttribute(F fn, hipFuncAttribute a, int v) {
  return hipFuncSetAttribute(reinterpret_cast<const void*>(fn), a, v);
}
template <class F> inline hipError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, F fn, int threads, size_t smem) {
  return hipOccupancyMaxActiveBlocksPerMultiprocessor(n, reinterpret_cast<const void*>(fn), threads, smem);
}
template <class F> inline hipError_t cudaLaunchCooperativeKernel(F fn, dim3 grid, dim3 block, void** args, size_t smem,
                                                                 hipStream_t st) {
  return hipLaunchCooperativeKernel(reinterpret_cast<const void*>(fn), grid, block, args, (unsigned int)smem, st);
}
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* x, hipGraph_t g, unsigned long long flags) {
  return hipGraphInstantiateWithFlags(x, g, flags);
}

// ---------------------------------------------------------------- what hipBLASLt does not have
// A preference or descriptor attribute cuBLASLt has and hipBLASLt does not is accepted and ignored: the reduction
// scheme mask (hipBLASLt's split-K reduces in the same kernel) and FP8 fast accumulation (a Hopper mode)
#define CUBLASLT_REDUCTION_SCHEME_NONE 0u
#define CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK ((hipblasLtMatmulPreferenceAttributes_t)0x7fffffff)
#define CUBLASLT_MATMUL_DESC_FAST_ACCUM ((hipblasLtMatmulDescAttributes_t)0x7fffffff)
inline hipblasStatus_t lfHipLtPreferenceSetAttribute(hipblasLtMatmulPreference_t p, hipblasLtMatmulPreferenceAttributes_t a,
                                                     const void* buf, size_t n) {
  return a == CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK ? HIPBLAS_STATUS_SUCCESS
                                                         : hipblasLtMatmulPreferenceSetAttribute(p, a, buf, n);
}
inline hipblasStatus_t lfHipLtDescSetAttribute(hipblasLtMatmulDesc_t d, hipblasLtMatmulDescAttributes_t a, const void* buf,
                                               size_t n) {
  return a == CUBLASLT_MATMUL_DESC_FAST_ACCUM ? HIPBLAS_STATUS_SUCCESS : hipblasLtMatmulDescSetAttribute(d, a, buf, n);
}
#define cublasLtMatmulPreferenceSetAttribute lfHipLtPreferenceSetAttribute
#define cublasLtMatmulDescSetAttribute lfHipLtDescSetAttribute
// An algorithm's configuration cannot be read, nor an algorithm checked against other layouts: both answer "not
// supported", and the callers then keep the library's own choice
#define CUBLASLT_ALGO_CONFIG_TILE_ID 0
#define CUBLASLT_ALGO_CONFIG_SPLITK_NUM 1
#define CUBLASLT_MATMUL_TILE_128x128 (-1)
inline hipblasStatus_t cublasLtMatmulAlgoConfigGetAttribute(const hipblasLtMatmulAlgo_t*, int, void*, size_t, size_t*) {
  return HIPBLAS_STATUS_NOT_SUPPORTED;
}
inline hipblasStatus_t cublasLtMatmulAlgoCheck(hipblasLtHandle_t, hipblasLtMatmulDesc_t, hipblasLtMatrixLayout_t,
                                               hipblasLtMatrixLayout_t, hipblasLtMatrixLayout_t, hipblasLtMatrixLayout_t,
                                               const hipblasLtMatmulAlgo_t*, hipblasLtMatmulHeuristicResult_t*) {
  return HIPBLAS_STATUS_NOT_SUPPORTED;
}

// ---------------------------------------------------------------- the driver API's virtual memory types (common.cuh's
// scratch pages, which call the runtime's hipMem* directly on HIP)
typedef hipError_t CUresult;
#define CUDA_SUCCESS hipSuccess
#define CUDA_ERROR_OUT_OF_MEMORY hipErrorOutOfMemory
typedef unsigned long long CUdeviceptr;
typedef hipMemGenericAllocationHandle_t CUmemGenericAllocationHandle;
typedef hipMemAllocationProp CUmemAllocationProp;
typedef hipMemAccessDesc CUmemAccessDesc;
#define CU_MEM_ALLOCATION_TYPE_PINNED hipMemAllocationTypePinned
#define CU_MEM_LOCATION_TYPE_DEVICE hipMemLocationTypeDevice
#define CU_MEM_ACCESS_FLAGS_PROT_READWRITE hipMemAccessFlagsProtReadWrite

// ---------------------------------------------------------------- 16-bit and 8-bit floating point
// CUDA's __half2_raw has two unsigned shorts (HIP's two __half_raw): the code fills one only to convert it to e4m3
struct lfHalf2Raw { unsigned short x, y; };
#define __half2_raw lfHalf2Raw
typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat162 __nv_bfloat162;
__host__ __device__ inline __hip_bfloat162 __floats2bfloat162_rn(float a, float b) {
  return __float22bfloat162_rn(make_float2(a, b));
}
// e4m3 in the encoding the GPU's FP8 instructions and hipBLASLt take: FNUZ on gfx94x (MI300: largest 240, bias 8, one
// NaN), OCP (NVIDIA's: largest 448) on gfx950 and gfx12. One storage type in the host and every device pass (hip_fp8.h's
// own types differ between passes, which would give a kernel templated on them two names); a device pass converts in
// its target's encoding, the host pass in the running GPU's (lfE4m3Fnuz)
#if !defined(__HIPCC_RTC__)
inline bool lfE4m3Fnuz() {
  static const bool fnuz = [] {
    int d = 0; hipDeviceProp_t p;
    if (hipGetDevice(&d) != hipSuccess || hipGetDeviceProperties(&p, d) != hipSuccess) return false;
    return strncmp(p.gcnArchName, "gfx94", 5) == 0;
  }();
  return fnuz;
}
// rocBLAS hands every GEMM on gfx12 to hipBLASLt by default (ROCBLAS_USE_HIPBLASLT), asking its heuristic for one
// solution; hipBLASLt 1.3's f32 heuristic on gfx12 ranks several solutions equal and returns a different first one from
// one process to the next, so two folds of one input run different kernels (each deterministic, their sums rounded in
// another order) and differ in the last bits, which a chaotic input makes gross (AF3's kitchen-sink job: 5 A apart,
// where rocBLAS's own gfx12 kernels gave the same bits four times in four). The f16 heuristics return the same first
// solution every time, and rocBLAS's own gfx12 f16 kernels run a deep MSA's trunk 4x slower than hipBLASLt's, so only
// the f32 GEMMs leave hipBLASLt: rocBLAS reads the variable when a handle is made, so on an RDNA4 card (gfx120x, where
// this was seen) every handle gets a twin made with it off, on the same stream, workspace and math mode, and the f32
// entry points (the Sgemm forms, and GemmEx with f32 inputs) run on the twin. An environment that sets the variable
// itself is left as it says, with no twin. The handle and its twin are made under one lock, so a handle of one thread
// is never created inside another thread's window with the variable at 0 (a --multi lane's handle made then would
// run every GEMM on rocBLAS's kernels for the process's life); the toggle is still visible to any other thread that
// reads the environment at that instant, which no public rocBLAS or hipBLAS API avoids (the variable is the only
// per-handle switch)
// (an MI300-series GPU, gfx942: rocBLAS from ROCm 10.2 on hands hipBLASLt GEMMs that 10.1's ran itself, half-precision
// ones among them (the f32 twin alone does not bring the 10.1 result back). The f16 and bf16 triangle contractions
// then run on other kernels, their sums rounded in another order, and hipBLASLt loads a kernel library a problem type
// at the first call: cf-af3's 6MRR fold 2.5 s where it was 0.6 s. So every handle there is made with the variable at 0
// and has no twin: each GEMM runs on the kernels it ran on with ROCm 10.1, to the bit, and the GEMMs this code wants
// on hipBLASLt call it themselves)
inline std::mutex& lfBlasMutex() { static std::mutex m; return m; }
inline std::vector<std::pair<hipblasHandle_t, hipblasHandle_t>>& lfBlasTwins() {
  static std::vector<std::pair<hipblasHandle_t, hipblasHandle_t>> v;
  return v;
}
inline hipblasHandle_t lfBlasF32(hipblasHandle_t h) {
  std::lock_guard<std::mutex> lock(lfBlasMutex());
  for (auto& t : lfBlasTwins()) if (t.first == h) return t.second;
  return h;
}
inline hipblasStatus_t lfBlasCreate(hipblasHandle_t* h) {
  // 0: as rocBLAS routes; 1: gfx120x, a twin for the f32 GEMMs; 2: gfx942, every GEMM on rocBLAS's own kernels
  static const int route = [] {
    int d = 0; hipDeviceProp_t p;
    if (getenv("ROCBLAS_USE_HIPBLASLT") != nullptr || hipGetDevice(&d) != hipSuccess ||
        hipGetDeviceProperties(&p, d) != hipSuccess) return 0;
    return strncmp(p.gcnArchName, "gfx120", 6) == 0 ? 1 : strncmp(p.gcnArchName, "gfx942", 6) == 0 ? 2 : 0;
  }();
  if (!route) return hipblasCreate(h);
  std::lock_guard<std::mutex> lock(lfBlasMutex());
  if (route == 2) {
    setenv("ROCBLAS_USE_HIPBLASLT", "0", 1);
    hipblasStatus_t st = hipblasCreate(h);
    unsetenv("ROCBLAS_USE_HIPBLASLT");
    return st;
  }
  hipblasStatus_t st = hipblasCreate(h);
  if (st != HIPBLAS_STATUS_SUCCESS) return st;
  hipblasHandle_t twin = nullptr;
  setenv("ROCBLAS_USE_HIPBLASLT", "0", 1);
  st = hipblasCreate(&twin);
  unsetenv("ROCBLAS_USE_HIPBLASLT");
  if (st == HIPBLAS_STATUS_SUCCESS) lfBlasTwins().push_back({*h, twin});
  return st;
}
inline hipblasStatus_t lfBlasDestroy(hipblasHandle_t h) {
  hipblasHandle_t twin = nullptr;
  {
    std::lock_guard<std::mutex> lock(lfBlasMutex());
    auto& v = lfBlasTwins();
    for (auto it = v.begin(); it != v.end(); ++it) if (it->first == h) { twin = it->second; v.erase(it); break; }
  }
  if (twin) hipblasDestroy(twin);
  return hipblasDestroy(h);
}
template <class F, class... A> inline hipblasStatus_t lfBlasBoth(F f, hipblasHandle_t h, A... a) {
  hipblasHandle_t twin = lfBlasF32(h);
  if (twin != h) { hipblasStatus_t st = f(twin, a...); if (st != HIPBLAS_STATUS_SUCCESS) return st; }
  return f(h, a...);
}
inline hipblasStatus_t lfBlasSetStream(hipblasHandle_t h, hipStream_t s) { return lfBlasBoth(hipblasSetStream, h, s); }
inline hipblasStatus_t lfBlasSetWorkspace(hipblasHandle_t h, void* p, size_t n) { return lfBlasBoth(hipblasSetWorkspace, h, p, n); }
inline hipblasStatus_t lfBlasSetMathMode(hipblasHandle_t h, hipblasMath_t m) { return lfBlasBoth(hipblasSetMathMode, h, m); }
template <class... A> inline hipblasStatus_t lfBlasSgemm(hipblasHandle_t h, A... a) { return hipblasSgemm(lfBlasF32(h), a...); }
template <class... A> inline hipblasStatus_t lfBlasSgemmStridedBatched(hipblasHandle_t h, A... a) {
  return hipblasSgemmStridedBatched(lfBlasF32(h), a...);
}
template <class... A> inline hipblasStatus_t lfBlasGemmEx(hipblasHandle_t h, hipblasOperation_t ta, hipblasOperation_t tb,
                                                           int m, int n, int k, const void* alpha, const void* a,
                                                           hipDataType at, A... rest) {
  return hipblasGemmEx(at == HIP_R_32F ? lfBlasF32(h) : h, ta, tb, m, n, k, alpha, a, at, rest...);
}
// (hipBLAS takes the batch's pointer arrays as const void*[] and void*[], cuBLAS as const void* const[] and void* const[])
inline hipblasStatus_t lfBlasGemmBatchedEx(hipblasHandle_t h, hipblasOperation_t ta, hipblasOperation_t tb, int m, int n, int k,
                                           const void* alpha, const void* const* a, hipDataType at, int lda,
                                           const void* const* b, hipDataType bt, int ldb, const void* beta, void* const* c,
                                           hipDataType ct, int ldc, int batch, hipblasComputeType_t compute, hipblasGemmAlgo_t algo) {
  return hipblasGemmBatchedEx(at == HIP_R_32F ? lfBlasF32(h) : h, ta, tb, m, n, k, alpha, const_cast<const void**>(a), at, lda,
                              const_cast<const void**>(b), bt, ldb, beta, const_cast<void**>(c), ct, ldc, batch, compute, algo);
}
template <class... A> inline hipblasStatus_t lfBlasGemmStridedBatchedEx(hipblasHandle_t h, hipblasOperation_t ta,
                                                                         hipblasOperation_t tb, int m, int n, int k,
                                                                         const void* alpha, const void* a, hipDataType at,
                                                                         A... rest) {
  return hipblasGemmStridedBatchedEx(at == HIP_R_32F ? lfBlasF32(h) : h, ta, tb, m, n, k, alpha, a, at, rest...);
}
#endif
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__)
#define LF_E4M3 __HIP_E4M3_FNUZ
#else
#define LF_E4M3 __HIP_E4M3
#endif
#else
#define LF_E4M3 (lfE4m3Fnuz() ? __HIP_E4M3_FNUZ : __HIP_E4M3)
#endif
typedef unsigned char __nv_fp8_storage_t;
typedef unsigned short __nv_fp8x2_storage_t;
enum __nv_saturation_t { __NV_NOSAT = 0, __NV_SATFINITE = 1 };
enum __nv_fp8_interpretation_t { __NV_E4M3 = 0, __NV_E5M2 = 1 };
__host__ __device__ inline __nv_fp8_storage_t __nv_cvt_float_to_fp8(float x, __nv_saturation_t, __nv_fp8_interpretation_t) {
  return __hip_cvt_float_to_fp8(x, __HIP_SATFINITE, LF_E4M3);
}
__host__ __device__ inline __nv_fp8x2_storage_t __nv_cvt_float2_to_fp8x2(float2 x, __nv_saturation_t s,
                                                                          __nv_fp8_interpretation_t i) {
  return (__nv_fp8x2_storage_t)(__nv_cvt_float_to_fp8(x.x, s, i) | (__nv_cvt_float_to_fp8(x.y, s, i) << 8));
}
__host__ __device__ inline __nv_fp8x2_storage_t __nv_cvt_halfraw2_to_fp8x2(lfHalf2Raw x, __nv_saturation_t s,
                                                                            __nv_fp8_interpretation_t i) {
  __half_raw lo, hi; lo.x = x.x; hi.x = x.y;
  return __nv_cvt_float2_to_fp8x2(make_float2(__half2float(__half(lo)), __half2float(__half(hi))), s, i);
}
struct __nv_fp8_e4m3 {
  __nv_fp8_storage_t __x;
  __nv_fp8_e4m3() = default;
  __host__ __device__ explicit __nv_fp8_e4m3(float f) : __x(__nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3)) {}
  __host__ __device__ explicit operator float() const { return __half2float(__half(__hip_cvt_fp8_to_halfraw(__x, LF_E4M3))); }
};
struct __nv_fp8x2_e4m3 {
  __nv_fp8x2_storage_t __x;
  __nv_fp8x2_e4m3() = default;
  __host__ __device__ explicit __nv_fp8x2_e4m3(float2 f) : __x(__nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3)) {}
  __host__ __device__ explicit operator float2() const {
    return make_float2(__half2float(__half(__hip_cvt_fp8_to_halfraw((__nv_fp8_storage_t)(__x & 0xff), LF_E4M3))),
                       __half2float(__half(__hip_cvt_fp8_to_halfraw((__nv_fp8_storage_t)(__x >> 8), LF_E4M3))));
  }
};

// ---------------------------------------------------------------- device intrinsics HIP spells differently or lacks
__device__ inline __half2 __hmax2(__half2 a, __half2 b) { return __halves2half2(__hmax(__low2half(a), __low2half(b)),
                                                                                __hmax(__high2half(a), __high2half(b))); }
__device__ inline __hip_bfloat16 __ldg(const __hip_bfloat16* p) { return *p; }
__device__ inline void __nanosleep(unsigned int) { __builtin_amdgcn_s_sleep(1); }
#define __trap __builtin_trap
#define __float2bfloat16_rn __float2bfloat16   // (HIP's conversion rounds to nearest even)

// ---------------------------------------------------------------- warps
// This code's warp is 32 lanes throughout (lane = threadIdx.x & 31, warp = threadIdx.x >> 5), and every warp-wide call
// names that warp with a 32-bit full mask. A 64-lane wavefront holds two such warps, so a call with a 32-bit mask works
// within its own 32-lane half: shuffles at width 32 (the source lane relative to that half), and the ballot of that
// half alone. On a 32-lane wavefront these are the plain operations.
template <typename T> __device__ inline T lfShfl32(T v, int lane, int width) {
  if constexpr (std::is_arithmetic_v<T>) return __shfl(v, lane, width);
  else {
    static_assert(sizeof(T) == 4, "a 4-byte value");
    int u; __builtin_memcpy(&u, &v, 4); u = __shfl(u, lane, width); __builtin_memcpy(&v, &u, 4); return v;
  }
}
template <typename T> __device__ inline T lfShflXor32(T v, int mask, int width) {
  if constexpr (std::is_arithmetic_v<T>) return __shfl_xor(v, mask, width);
  else {
    static_assert(sizeof(T) == 4, "a 4-byte value");
    int u; __builtin_memcpy(&u, &v, 4); u = __shfl_xor(u, mask, width); __builtin_memcpy(&v, &u, 4); return v;
  }
}
template <typename T> __device__ inline T __shfl_sync(unsigned int, T v, int lane, int width = 32) {
  return lfShfl32(v, lane, width);
}
template <typename T> __device__ inline T __shfl_xor_sync(unsigned int, T v, int mask, int width = 32) {
  return lfShflXor32(v, mask, width);
}
template <typename T> __device__ inline T __shfl_down_sync(unsigned int, T v, unsigned int delta, int width = 32) {
  return __shfl_down(v, delta, width);
}
template <typename T> __device__ inline T __shfl_up_sync(unsigned int, T v, unsigned int delta, int width = 32) {
  return __shfl_up(v, delta, width);
}
__device__ inline unsigned int __ballot_sync(unsigned int, int predicate) {
  return (unsigned int)(__ballot(predicate) >> (__lane_id() & ~31u));
}
__device__ inline int __any_sync(unsigned int m, int predicate) { return __ballot_sync(m, predicate) != 0; }
__device__ inline int __all_sync(unsigned int m, int predicate) { return __ballot_sync(m, predicate) == 0xffffffffu; }

// ---------------------------------------------------------------- shared memory addresses
// A 32-bit shared-memory address, as the PTX helpers' __cvta_generic_to_shared gives one
__device__ inline size_t __cvta_generic_to_shared(const void* p) {
  return (size_t)(const __attribute__((address_space(3))) char*)p;
}
