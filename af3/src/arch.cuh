// LF_CUDA_ARCH: the architecture the device code takes its paths for - __CUDA_ARCH__ in nvcc's device pass, undefined
// in its host pass. On HIP (AMD GPUs) it is 700 in both passes: the Volta paths, which use no NVIDIA-only instruction
// (their mma and ldmatrix are warp shuffles), and in the host pass too, since clang checks an asm statement's
// constraints there as well
// LF_MFMA / LF_WMMA / LF_WMMA12: the device pass of an AMD GPU with matrix cores the port has a fragment layer for
// (mfma.cuh): the Volta paths' m16n8k16 then runs on v_mfma_f32_16x16x16_f16 (CDNA, wave64) or v_wmma_f32_16x16x16_f16
// (RDNA3 and RDNA4, wave32; the two generations lay the operands out differently) instead of the shuffles. All 0
// everywhere else, the host pass included; LF_MATRIX is any of them
#pragma once
#if defined(__HIP__)
#define LF_CUDA_ARCH 700
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__))
#define LF_MFMA 1
#else
#define LF_MFMA 0
#endif
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
                                        defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
#define LF_WMMA 1
#else
#define LF_WMMA 0
#endif
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define LF_WMMA12 1
#else
#define LF_WMMA12 0
#endif
#elif defined(__CUDA_ARCH__)
#define LF_CUDA_ARCH __CUDA_ARCH__
#define LF_MFMA 0
#define LF_WMMA 0
#define LF_WMMA12 0
#else
#define LF_MFMA 0
#define LF_WMMA 0
#define LF_WMMA12 0
#endif
#define LF_MATRIX (LF_MFMA || LF_WMMA || LF_WMMA12)
