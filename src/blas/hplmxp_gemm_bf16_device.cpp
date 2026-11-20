#include "hplmxp.hpp"
#include <hip/hip_bf16.h>
#include <cstdlib>

/* Experimental: trailing-update GEMM through bf16.  The fp16 panels are converted to bf16,
 * D = alpha * L * U^T is computed into a bf16 scratch tile (gfx1250 only has a fast kernel when
 * C/D are 16-bit), then added to the fp32 trailing matrix.  Enabled by env HPLMXP_BF16=1. */

namespace {

__global__ void cvt_h2b_kernel(const size_t rows, const size_t cols, const __half* __restrict__ a,
                               const size_t lda, __hip_bfloat16* __restrict__ b) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = rows * cols;
  for(; idx < total; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t i = idx % rows, j = idx / rows;
    b[idx] = __float2bfloat16(__half2float(a[i + j * lda]));
  }
}

__global__ void add_bf16_kernel(const size_t m, const size_t nc, const __hip_bfloat16* __restrict__ d,
                                float* __restrict__ c, const size_t ldc) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = m * nc;
  for(; idx < total; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t i = idx % m, j = idx / m;
    c[i + j * ldc] += __bfloat162float(d[idx]);
  }
}

__hip_bfloat16* g_L = nullptr; size_t g_Lsz = 0;
__hip_bfloat16* g_U = nullptr; size_t g_Usz = 0;
__hip_bfloat16* g_D = nullptr; size_t g_Dsz = 0;

void ensure(__hip_bfloat16*& p, size_t& cur, size_t need) {
  if(need <= cur) return;
  if(p) HIP_CHECK(hipFree(p));
  HIP_CHECK(hipMalloc(&p, need * sizeof(__hip_bfloat16)));
  cur = need;
}

} // namespace

bool HPLMXP_bf16_enabled() {
  static const bool on = (std::getenv("HPLMXP_BF16") != nullptr) && std::atoi(std::getenv("HPLMXP_BF16")) != 0;
  return on;
}

/* returns true when handled */
bool HPLMXP_gemmNT_bf16(const int m, const int n, const int k, const float alpha, const __half* a,
                        const int lda, const __half* b, const int ldb, const float beta, float* c,
                        const int ldc) {
  if(!HPLMXP_bf16_enabled()) return false;
  if(!(alpha == -1.0f && beta == 1.0f && m >= 2 * k && n >= 2 * k)) return false;

  const size_t NC = std::min<size_t>(n, std::max<size_t>(1024, ((size_t)2000000000 / m) / 1024 * 1024));
  ensure(g_L, g_Lsz, (size_t)m * k);
  ensure(g_U, g_Usz, (size_t)n * k);
  ensure(g_D, g_Dsz, (size_t)m * NC);

  const int T = 256;
  auto grid = [&](size_t total) { return dim3((unsigned)std::min<size_t>((total + T - 1) / T, 1u << 20)); };
  hipLaunchKernelGGL(cvt_h2b_kernel, grid((size_t)m * k), dim3(T), 0, computeStream, (size_t)m, (size_t)k, a, (size_t)lda, g_L);
  hipLaunchKernelGGL(cvt_h2b_kernel, grid((size_t)n * k), dim3(T), 0, computeStream, (size_t)n, (size_t)k, b, (size_t)ldb, g_U);

  const float zero = 0.0f;
  for(size_t j0 = 0; j0 < (size_t)n; j0 += NC) {
    const size_t nc = std::min<size_t>(NC, (size_t)n - j0);
    ROCBLAS_CHECK(rocblas_gemm_ex(blas_hdl, rocblas_operation_none, rocblas_operation_transpose, m, (int)nc, k,
                                  &alpha, g_L, rocblas_datatype_bf16_r, m, g_U + j0, rocblas_datatype_bf16_r, n,
                                  &zero, g_D, rocblas_datatype_bf16_r, m, g_D, rocblas_datatype_bf16_r, m,
                                  rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, rocblas_gemm_flags_none));
    hipLaunchKernelGGL(add_bf16_kernel, grid((size_t)m * nc), dim3(T), 0, computeStream, (size_t)m, nc, g_D,
                       c + j0 * (size_t)ldc, (size_t)ldc);
  }
  return true;
}
