// LF_CUDA_ARCH: the architecture the device code takes its paths for - __CUDA_ARCH__ in nvcc's device pass, undefined
// in its host pass. On HIP (AMD GPUs) it is 700 in both passes: the Volta paths, which use no NVIDIA-only instruction
// (their mma and ldmatrix are warp shuffles), and in the host pass too, since clang checks an asm statement's
// constraints there as well
#pragma once
#if defined(__HIP__)
#define LF_CUDA_ARCH 700
#elif defined(__CUDA_ARCH__)
#define LF_CUDA_ARCH __CUDA_ARCH__
#endif
