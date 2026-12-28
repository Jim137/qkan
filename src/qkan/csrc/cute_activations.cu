// Copyright (c) 2026, Jiun-Cheng Jiang. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// CuTe DSL CUDA pointwise activation kernels for the QKAN base path.
//
// QKANLayer applies `base_activation(x) * base_weight` alongside the quantum
// solver. When the solver runs on cuTe kernels, we want the base activation
// to stay on the same accelerator path — these kernels provide efficient
// f32/bf16 forward + backward for the standard activation set used by callers
// (silu / gelu_exact / gelu_tanh / relu / tanh / sigmoid).

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cute/tensor.hpp>

using namespace cute;

using bf16_t = cutlass::bfloat16_t;

// ====================================================================
// Activation kind enum (host-facing dispatch tag)
// ====================================================================

enum class ActKind : int {
    Silu      = 0,
    GeluExact = 1,
    GeluTanh  = 2,
    Relu      = 3,
    Tanh      = 4,
    Sigmoid   = 5,
};

// ====================================================================
// Constants
// ====================================================================

namespace {
constexpr int BLOCK_B = 256;
// Vectorized I/O: each thread loads/stores a 128-bit (int4) chunk. That is
// 8 bf16 elements or 4 f32 elements per thread, which keeps this
// bandwidth-bound kernel close to peak HBM throughput.
template <typename T> struct vec_traits;
template <> struct vec_traits<bf16_t> { static constexpr int VEC = 8; };
template <> struct vec_traits<float>  { static constexpr int VEC = 4; };
// gelu_tanh constants: y = 0.5 x (1 + tanh(SQRT_2_OVER_PI (x + GELU_C * x^3)))
constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
constexpr float GELU_C         = 0.044715f;
// gelu_exact derivative uses the standard normal pdf φ(x) = (1/√(2π)) exp(-x²/2)
constexpr float INV_SQRT_2     = 0.7071067811865476f;
constexpr float INV_SQRT_2PI   = 0.3989422804014327f;
}  // namespace

// ====================================================================
// Pointwise math (compute always in f32)
// ====================================================================

__device__ __forceinline__ float silu_fwd(float x) {
    // s = sigmoid(x) = 1 / (1 + exp(-x));  y = x * s
    float s = 1.0f / (1.0f + __expf(-x));
    return x * s;
}

__device__ __forceinline__ float silu_bwd(float x, float gy) {
    // dy/dx = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
    float s = 1.0f / (1.0f + __expf(-x));
    return gy * (s * (1.0f + x * (1.0f - s)));
}

__device__ __forceinline__ float gelu_exact_fwd(float x) {
    // y = 0.5 * x * (1 + erf(x / sqrt(2)))
    return 0.5f * x * (1.0f + erff(x * INV_SQRT_2));
}

__device__ __forceinline__ float gelu_exact_bwd(float x, float gy) {
    // dy/dx = 0.5 * (1 + erf(x/√2)) + x * φ(x), where φ(x) = (1/√2π) exp(-x²/2)
    float erf_term = erff(x * INV_SQRT_2);
    float pdf      = INV_SQRT_2PI * __expf(-0.5f * x * x);
    return gy * (0.5f * (1.0f + erf_term) + x * pdf);
}

__device__ __forceinline__ float gelu_tanh_fwd(float x) {
    // y = 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
    float x3 = x * x * x;
    float u  = SQRT_2_OVER_PI * (x + GELU_C * x3);
    return 0.5f * x * (1.0f + tanhf(u));
}

__device__ __forceinline__ float gelu_tanh_bwd(float x, float gy) {
    // Let u = √(2/π) (x + 0.044715 x³), t = tanh(u).
    // dy/dx = 0.5*(1 + t) + 0.5*x*(1 - t²) * du/dx
    //       = 0.5*(1 + t) + 0.5*x*(1 - t²) * √(2/π) * (1 + 3*0.044715*x²)
    float x2 = x * x;
    float x3 = x2 * x;
    float u  = SQRT_2_OVER_PI * (x + GELU_C * x3);
    float t  = tanhf(u);
    float dudx = SQRT_2_OVER_PI * (1.0f + 3.0f * GELU_C * x2);
    float dy = 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * dudx;
    return gy * dy;
}

__device__ __forceinline__ float relu_fwd(float x) {
    return x > 0.0f ? x : 0.0f;
}

__device__ __forceinline__ float relu_bwd(float x, float gy) {
    return x > 0.0f ? gy : 0.0f;
}

__device__ __forceinline__ float tanh_fwd(float x) {
    return tanhf(x);
}

__device__ __forceinline__ float tanh_bwd(float x, float gy) {
    // dy/dx = 1 - tanh²(x)  — recompute tanh, cheap on f32 fast-math
    float t = tanhf(x);
    return gy * (1.0f - t * t);
}

__device__ __forceinline__ float sigmoid_fwd(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_bwd(float x, float gy) {
    float s = 1.0f / (1.0f + __expf(-x));
    return gy * (s * (1.0f - s));
}

// Second order: vg * act''(x), the cotangent of x for a cotangent v of the
// backward's result, with vg = v * gy.  Relu's is zero.

__device__ __forceinline__ float silu_bwd2(float x, float vg) {
    // d²y/dx² = sigmoid'(x) * (2 + x * (1 - 2 sigmoid(x)))
    float s = 1.0f / (1.0f + __expf(-x));
    return vg * (s * (1.0f - s) * (2.0f + x * (1.0f - 2.0f * s)));
}

__device__ __forceinline__ float gelu_exact_bwd2(float x, float vg) {
    // d²y/dx² = φ(x) * (2 - x²), since φ'(x) = -x φ(x)
    float x2 = x * x;
    return vg * (INV_SQRT_2PI * __expf(-0.5f * x2) * (2.0f - x2));
}

__device__ __forceinline__ float gelu_tanh_bwd2(float x, float vg) {
    // With u, t, du/dx as in gelu_tanh_bwd and d²u/dx² = √(2/π) * 6*0.044715*x:
    // d²y/dx² = (1 - t²) * (du/dx + x * (0.5 * d²u/dx² - t * (du/dx)²))
    float x2 = x * x;
    float u  = SQRT_2_OVER_PI * (x + GELU_C * x2 * x);
    float t  = tanhf(u);
    float dudx     = SQRT_2_OVER_PI * (1.0f + 3.0f * GELU_C * x2);
    float half_d2u = SQRT_2_OVER_PI * 3.0f * GELU_C * x;
    // 1 - t² goes in before the factors that grow with x: once tanh saturates
    // the result is 0 as far out as gelu_tanh_bwd's, not 0 * inf.
    float sech2 = 1.0f - t * t;
    float a     = sech2 * dudx;
    return vg * (a + x * (sech2 * half_d2u - t * a * dudx));
}

__device__ __forceinline__ float tanh_bwd2(float x, float vg) {
    // d²y/dx² = -2 tanh(x) (1 - tanh²(x))
    float t = tanhf(x);
    return vg * (-2.0f * t * (1.0f - t * t));
}

__device__ __forceinline__ float sigmoid_bwd2(float x, float vg) {
    // d²y/dx² = sigmoid'(x) * (1 - 2 sigmoid(x))
    float s = 1.0f / (1.0f + __expf(-x));
    return vg * (s * (1.0f - s) * (1.0f - 2.0f * s));
}

// ====================================================================
// Pointwise math dispatch (compile-time)
// ====================================================================

template <ActKind KIND>
__device__ __forceinline__ float act_fwd(float x) {
    if      constexpr (KIND == ActKind::Silu)      return silu_fwd(x);
    else if constexpr (KIND == ActKind::GeluExact) return gelu_exact_fwd(x);
    else if constexpr (KIND == ActKind::GeluTanh)  return gelu_tanh_fwd(x);
    else if constexpr (KIND == ActKind::Relu)      return relu_fwd(x);
    else if constexpr (KIND == ActKind::Tanh)      return tanh_fwd(x);
    else /* Sigmoid */                             return sigmoid_fwd(x);
}

template <ActKind KIND>
__device__ __forceinline__ float act_bwd(float x, float gy) {
    if      constexpr (KIND == ActKind::Silu)      return silu_bwd(x, gy);
    else if constexpr (KIND == ActKind::GeluExact) return gelu_exact_bwd(x, gy);
    else if constexpr (KIND == ActKind::GeluTanh)  return gelu_tanh_bwd(x, gy);
    else if constexpr (KIND == ActKind::Relu)      return relu_bwd(x, gy);
    else if constexpr (KIND == ActKind::Tanh)      return tanh_bwd(x, gy);
    else /* Sigmoid */                             return sigmoid_bwd(x, gy);
}

template <ActKind KIND>
__device__ __forceinline__ float act_bwd2(float x, float vg) {
    if      constexpr (KIND == ActKind::Silu)      return silu_bwd2(x, vg);
    else if constexpr (KIND == ActKind::GeluExact) return gelu_exact_bwd2(x, vg);
    else if constexpr (KIND == ActKind::GeluTanh)  return gelu_tanh_bwd2(x, vg);
    else if constexpr (KIND == ActKind::Relu)      return 0.0f;
    else if constexpr (KIND == ActKind::Tanh)      return tanh_bwd2(x, vg);
    else /* Sigmoid */                             return sigmoid_bwd2(x, vg);
}

// ====================================================================
// Templated 1D forward / backward kernels
// ====================================================================
//
// One kernel per (kind × direction). IOT is the I/O dtype (float or bf16_t);
// compute is always f32. The fast path uses vectorized 128-bit (int4) I/O —
// 8 bf16 or 4 f32 elements per thread — to saturate HBM bandwidth on the
// large-tensor case. A scalar tail kernel handles the remainder.

// Element counts and thread indices are int64_t throughout: tensors past
// 2^31 elements are reachable (batch tokens x d_model), and int32 truncation
// here silently skipped the launch, returning uninitialized memory.

template <typename IOT, ActKind KIND>
__global__ void cute_act_fwd_kernel_vec(
    const IOT* __restrict__ x_ptr,
    IOT* __restrict__ y_ptr,
    int64_t n_vec)
{
    // n_vec = floor(n / VEC); each thread handles one VEC-wide chunk.
    constexpr int VEC = vec_traits<IOT>::VEC;
    int64_t idx = (int64_t)blockIdx.x * BLOCK_B + threadIdx.x;
    if (idx >= n_vec) return;

    // 128-bit load: launch_fwd only takes this path when every pointer is
    // 16-byte aligned.
    const int4* xv4 = reinterpret_cast<const int4*>(x_ptr) + idx;
    int4*       yv4 = reinterpret_cast<int4*>(y_ptr)       + idx;

    int4 packed = __ldg(xv4);
    IOT xs[VEC];
    IOT ys[VEC];
    *reinterpret_cast<int4*>(xs) = packed;
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
        ys[i] = IOT(act_fwd<KIND>(float(xs[i])));
    }
    *yv4 = *reinterpret_cast<int4*>(ys);
}

template <typename IOT, ActKind KIND>
__global__ void cute_act_fwd_kernel_tail(
    const IOT* __restrict__ x_ptr,
    IOT* __restrict__ y_ptr,
    int64_t n_start, int64_t n)
{
    int64_t idx = n_start + (int64_t)blockIdx.x * BLOCK_B + threadIdx.x;
    if (idx >= n) return;
    y_ptr[idx] = IOT(act_fwd<KIND>(float(x_ptr[idx])));
}

template <typename IOT, ActKind KIND>
__global__ void cute_act_bwd_kernel_vec(
    const IOT* __restrict__ x_ptr,
    const IOT* __restrict__ grad_y_ptr,
    IOT* __restrict__ grad_x_ptr,
    int64_t n_vec)
{
    constexpr int VEC = vec_traits<IOT>::VEC;
    int64_t idx = (int64_t)blockIdx.x * BLOCK_B + threadIdx.x;
    if (idx >= n_vec) return;

    const int4* xv4  = reinterpret_cast<const int4*>(x_ptr)      + idx;
    const int4* gyv4 = reinterpret_cast<const int4*>(grad_y_ptr) + idx;
    int4*       gxv4 = reinterpret_cast<int4*>(grad_x_ptr)       + idx;

    int4 xp  = __ldg(xv4);
    int4 gyp = __ldg(gyv4);
    IOT xs[VEC], gys[VEC], gxs[VEC];
    *reinterpret_cast<int4*>(xs)  = xp;
    *reinterpret_cast<int4*>(gys) = gyp;
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
        gxs[i] = IOT(act_bwd<KIND>(float(xs[i]), float(gys[i])));
    }
    *gxv4 = *reinterpret_cast<int4*>(gxs);
}

template <typename IOT, ActKind KIND>
__global__ void cute_act_bwd_kernel_tail(
    const IOT* __restrict__ x_ptr,
    const IOT* __restrict__ grad_y_ptr,
    IOT* __restrict__ grad_x_ptr,
    int64_t n_start, int64_t n)
{
    int64_t idx = n_start + (int64_t)blockIdx.x * BLOCK_B + threadIdx.x;
    if (idx >= n) return;
    grad_x_ptr[idx] = IOT(act_bwd<KIND>(float(x_ptr[idx]), float(grad_y_ptr[idx])));
}

// Second order.  One element per thread, as in the tail kernels.
template <typename IOT, ActKind KIND>
__global__ void cute_act_bwd2_kernel(
    const IOT* __restrict__ x_ptr,
    const IOT* __restrict__ grad_y_ptr,
    const IOT* __restrict__ v_ptr,
    IOT* __restrict__ c_x_ptr,
    int64_t n)
{
    int64_t idx = (int64_t)blockIdx.x * BLOCK_B + threadIdx.x;
    if (idx >= n) return;
    c_x_ptr[idx] = IOT(act_bwd2<KIND>(
        float(x_ptr[idx]), float(v_ptr[idx]) * float(grad_y_ptr[idx])));
}

// ====================================================================
// Dispatch helpers
// ====================================================================

// Switch on runtime kind → call a templated kernel for each compile-time KIND.
// `if constexpr` cannot operate on a runtime value, so we expand a switch.
#define DISPATCH_KIND(kind, IOT, KERNEL, grid, n, ...) \
    do { \
        switch (kind) { \
            case ActKind::Silu: \
                KERNEL<IOT, ActKind::Silu>     <<<grid, BLOCK_B, 0, stream>>>(__VA_ARGS__); break; \
            case ActKind::GeluExact: \
                KERNEL<IOT, ActKind::GeluExact><<<grid, BLOCK_B, 0, stream>>>(__VA_ARGS__); break; \
            case ActKind::GeluTanh: \
                KERNEL<IOT, ActKind::GeluTanh> <<<grid, BLOCK_B, 0, stream>>>(__VA_ARGS__); break; \
            case ActKind::Relu: \
                KERNEL<IOT, ActKind::Relu>     <<<grid, BLOCK_B, 0, stream>>>(__VA_ARGS__); break; \
            case ActKind::Tanh: \
                KERNEL<IOT, ActKind::Tanh>     <<<grid, BLOCK_B, 0, stream>>>(__VA_ARGS__); break; \
            case ActKind::Sigmoid: \
                KERNEL<IOT, ActKind::Sigmoid>  <<<grid, BLOCK_B, 0, stream>>>(__VA_ARGS__); break; \
        } \
        C10_CUDA_KERNEL_LAUNCH_CHECK(); \
    } while (0)

static inline ActKind to_act_kind(int kind_int) {
    switch (kind_int) {
        case 0: return ActKind::Silu;
        case 1: return ActKind::GeluExact;
        case 2: return ActKind::GeluTanh;
        case 3: return ActKind::Relu;
        case 4: return ActKind::Tanh;
        case 5: return ActKind::Sigmoid;
        default: TORCH_CHECK(false, "Unknown CuTe activation kind: ", kind_int);
    }
    return ActKind::Silu;  // unreachable
}

// ====================================================================
// Python-facing launchers (bound from cute_kernels.cu's PYBIND11_MODULE)
// ====================================================================

// Launch the vec kernel for the VEC-divisible prefix and the scalar tail kernel
// for the remainder (if any).  The vec kernel moves 16 bytes per access, so it
// needs every pointer 16-byte aligned: fresh allocations are, but a contiguous
// *view* keeps its storage offset in data_ptr() -- x[1:], or a later chunk of
// torch.chunk(x, k), can start at any element.  If any pointer is misaligned
// the scalar kernel takes the whole range instead.  Both kernels are no-ops
// when their grid is 0.
template <typename IOT>
static inline void launch_fwd(ActKind kind, const IOT* x, IOT* y, int64_t n,
                              cudaStream_t stream) {
    constexpr int VEC = vec_traits<IOT>::VEC;
    int64_t n_vec = is_byte_aligned<16>(x) && is_byte_aligned<16>(y) ? n / VEC : 0;
    int64_t n_aligned = n_vec * VEC;
    // cudaGetLastError() returns the last error from ANY prior call on this
    // thread; consume a stale one so the launch checks below cannot blame
    // these kernels for an unrelated earlier fault.
    C10_CUDA_CLEAR_ERROR();
    if (n_vec > 0) {
        dim3 grid(static_cast<unsigned int>((n_vec + BLOCK_B - 1) / BLOCK_B));
        DISPATCH_KIND(kind, IOT, cute_act_fwd_kernel_vec, grid, n_vec, x, y, n_vec);
    }
    if (n_aligned < n) {
        dim3 grid(static_cast<unsigned int>((n - n_aligned + BLOCK_B - 1) / BLOCK_B));
        DISPATCH_KIND(kind, IOT, cute_act_fwd_kernel_tail, grid, n, x, y, n_aligned, n);
    }
}

template <typename IOT>
static inline void launch_bwd(ActKind kind, const IOT* x, const IOT* gy,
                              IOT* gx, int64_t n, cudaStream_t stream) {
    constexpr int VEC = vec_traits<IOT>::VEC;
    int64_t n_vec =
        is_byte_aligned<16>(x) && is_byte_aligned<16>(gy) && is_byte_aligned<16>(gx)
        ? n / VEC : 0;
    int64_t n_aligned = n_vec * VEC;
    // cudaGetLastError() returns the last error from ANY prior call on this
    // thread; consume a stale one so the launch checks below cannot blame
    // these kernels for an unrelated earlier fault.
    C10_CUDA_CLEAR_ERROR();
    if (n_vec > 0) {
        dim3 grid(static_cast<unsigned int>((n_vec + BLOCK_B - 1) / BLOCK_B));
        DISPATCH_KIND(kind, IOT, cute_act_bwd_kernel_vec, grid, n_vec,
                      x, gy, gx, n_vec);
    }
    if (n_aligned < n) {
        dim3 grid(static_cast<unsigned int>((n - n_aligned + BLOCK_B - 1) / BLOCK_B));
        DISPATCH_KIND(kind, IOT, cute_act_bwd_kernel_tail, grid, n,
                      x, gy, gx, n_aligned, n);
    }
}

template <typename IOT>
static inline void launch_bwd2(ActKind kind, const IOT* x, const IOT* gy,
                               const IOT* v, IOT* cx, int64_t n,
                               cudaStream_t stream) {
    C10_CUDA_CLEAR_ERROR();  // as in launch_fwd
    dim3 grid(static_cast<unsigned int>((n + BLOCK_B - 1) / BLOCK_B));
    DISPATCH_KIND(kind, IOT, cute_act_bwd2_kernel, grid, n, x, gy, v, cx, n);
}

torch::Tensor cute_activation_forward(torch::Tensor x, int kind_int) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");
    auto x_c = x.is_contiguous() ? x : x.contiguous();
    int64_t n = x_c.numel();
    auto y = torch::empty_like(x_c);
    if (n == 0) return y;

    ActKind kind = to_act_kind(kind_int);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto dt = x_c.scalar_type();
    if (dt == torch::kBFloat16) {
        launch_fwd<bf16_t>(kind,
            reinterpret_cast<const bf16_t*>(x_c.data_ptr()),
            reinterpret_cast<bf16_t*>(y.data_ptr()),
            n, stream);
    } else if (dt == torch::kFloat32) {
        launch_fwd<float>(kind,
            x_c.data_ptr<float>(), y.data_ptr<float>(), n, stream);
    } else {
        TORCH_CHECK(false, "CuTe activation forward: unsupported dtype ", dt);
    }
    return y;
}

torch::Tensor cute_activation_backward(torch::Tensor grad_y, torch::Tensor x, int kind_int) {
    TORCH_CHECK(x.is_cuda() && grad_y.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(x.scalar_type() == grad_y.scalar_type(),
                "x and grad_y must have the same dtype");
    TORCH_CHECK(grad_y.device() == x.device(),
                "CuTe activation backward: grad_y is on ", grad_y.device(),
                " but x is on ", x.device());
    // The element count is taken from x, so a smaller grad_y would be read
    // past its end.
    TORCH_CHECK(grad_y.sizes() == x.sizes(),
                "CuTe activation backward: grad_y shape ", grad_y.sizes(),
                " must match x shape ", x.sizes());
    auto x_c  = x.is_contiguous() ? x : x.contiguous();
    auto gy_c = grad_y.is_contiguous() ? grad_y : grad_y.contiguous();
    int64_t n = x_c.numel();
    auto gx = torch::empty_like(x_c);
    if (n == 0) return gx;

    ActKind kind = to_act_kind(kind_int);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto dt = x_c.scalar_type();
    if (dt == torch::kBFloat16) {
        launch_bwd<bf16_t>(kind,
            reinterpret_cast<const bf16_t*>(x_c.data_ptr()),
            reinterpret_cast<const bf16_t*>(gy_c.data_ptr()),
            reinterpret_cast<bf16_t*>(gx.data_ptr()),
            n, stream);
    } else if (dt == torch::kFloat32) {
        launch_bwd<float>(kind,
            x_c.data_ptr<float>(), gy_c.data_ptr<float>(),
            gx.data_ptr<float>(), n, stream);
    } else {
        TORCH_CHECK(false, "CuTe activation backward: unsupported dtype ", dt);
    }
    return gx;
}

// c_x = v * grad_y * act''(x): the cotangent of x for a cotangent v of
// cute_activation_backward's result.
torch::Tensor cute_activation_backward2(torch::Tensor v, torch::Tensor grad_y,
                                        torch::Tensor x, int kind_int) {
    TORCH_CHECK(x.is_cuda() && grad_y.is_cuda() && v.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(x.scalar_type() == grad_y.scalar_type() && x.scalar_type() == v.scalar_type(),
                "x, grad_y and v must have the same dtype");
    TORCH_CHECK(grad_y.device() == x.device() && v.device() == x.device(),
                "CuTe activation second-order backward: grad_y is on ", grad_y.device(),
                " and v on ", v.device(), " but x is on ", x.device());
    // The element count is taken from x, as in the backward.
    TORCH_CHECK(grad_y.sizes() == x.sizes() && v.sizes() == x.sizes(),
                "CuTe activation second-order backward: grad_y shape ", grad_y.sizes(),
                " and v shape ", v.sizes(), " must match x shape ", x.sizes());
    auto x_c  = x.is_contiguous() ? x : x.contiguous();
    auto gy_c = grad_y.is_contiguous() ? grad_y : grad_y.contiguous();
    auto v_c  = v.is_contiguous() ? v : v.contiguous();
    int64_t n = x_c.numel();
    auto cx = torch::empty_like(x_c);
    if (n == 0) return cx;

    ActKind kind = to_act_kind(kind_int);
    auto stream = at::cuda::getCurrentCUDAStream();

    auto dt = x_c.scalar_type();
    if (dt == torch::kBFloat16) {
        launch_bwd2<bf16_t>(kind,
            reinterpret_cast<const bf16_t*>(x_c.data_ptr()),
            reinterpret_cast<const bf16_t*>(gy_c.data_ptr()),
            reinterpret_cast<const bf16_t*>(v_c.data_ptr()),
            reinterpret_cast<bf16_t*>(cx.data_ptr()),
            n, stream);
    } else if (dt == torch::kFloat32) {
        launch_bwd2<float>(kind,
            x_c.data_ptr<float>(), gy_c.data_ptr<float>(), v_c.data_ptr<float>(),
            cx.data_ptr<float>(), n, stream);
    } else {
        TORCH_CHECK(false, "CuTe activation second-order backward: unsupported dtype ", dt);
    }
    return cx;
}

#undef DISPATCH_KIND
