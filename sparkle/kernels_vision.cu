// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
// Qwen3.5/3.8 ViT CUDA kernels: GPU Catmull-Rom resize+patchify, GPU bilinear pos_embed + 2D RoPE,
// cached cuBLASLt BF16+bias GEMM, LayerNorm, gelu_pytorch_tanh, spatial merge, and FlashAttn d72.

#include "vision.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <vector>

namespace glitter::sparkscore {

namespace {

__device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f2bf(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ float catmull_rom(float x) {
  x = fabsf(x);
  if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
  if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
  return 0.0f;
}

// Pass 1 of separable Catmull-Rom bicubic resize: horizontal `[orig_h, orig_w, 3]` u8 -> `[orig_h, target_w, 3]` f32
__global__ void vision_resize_horiz_kernel(const std::uint8_t* __restrict__ src,
                                           float* __restrict__ dst, std::uint32_t orig_w,
                                           std::uint32_t orig_h, std::uint32_t target_w) {
  const std::uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= target_w || y >= orig_h) return;

  const float ratio = static_cast<float>(orig_w) / static_cast<float>(target_w);
  const float scale = fmaxf(ratio, 1.0f);
  const float support = 2.0f * scale;
  const float center = (static_cast<float>(x) + 0.5f) * ratio;
  const int left = max(0, static_cast<int>(floorf(center - support)));
  const int right = min(static_cast<int>(orig_w) - 1, static_cast<int>(ceilf(center + support)));

  float r = 0.0f, g = 0.0f, b = 0.0f, wsum = 0.0f;
  const std::size_t row_off = static_cast<std::size_t>(y) * orig_w * 3u;
  for (int ix = left; ix <= right; ++ix) {
    const float w = catmull_rom((static_cast<float>(ix) + 0.5f - center) / scale);
    if (w == 0.0f) continue;
    const std::size_t p = row_off + static_cast<std::size_t>(ix) * 3u;
    r += w * static_cast<float>(src[p]);
    g += w * static_cast<float>(src[p + 1]);
    b += w * static_cast<float>(src[p + 2]);
    wsum += w;
  }
  const float inv = (wsum != 0.0f) ? (1.0f / wsum) : 0.0f;
  const std::size_t doff = (static_cast<std::size_t>(y) * target_w + x) * 3u;
  dst[doff] = fminf(fmaxf(r * inv, 0.0f), 255.0f);
  dst[doff + 1] = fminf(fmaxf(g * inv, 0.0f), 255.0f);
  dst[doff + 2] = fminf(fmaxf(b * inv, 0.0f), 255.0f);
}

// Pass 2: vertical Catmull-Rom + SigLIP normalize `(val/255 - 0.5)/0.5` + temporal-dup patchify
// Output layout: `[P, C, T, Hp, Wp]` BF16 (`C=3, T=2, Hp=Wp=16 -> 1536 BF16/patch`).
__global__ void vision_resize_vert_patchify_kernel(const float* __restrict__ h_rgb,
                                                   __nv_bfloat16* __restrict__ patches,
                                                   std::uint32_t orig_h, std::uint32_t target_w,
                                                   std::uint32_t target_h, std::uint32_t ps,
                                                   std::uint32_t tp) {
  const std::uint32_t px = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t py = blockIdx.y * blockDim.y + threadIdx.y;
  if (px >= target_w || py >= target_h) return;

  const float ratio = static_cast<float>(orig_h) / static_cast<float>(target_h);
  const float scale = fmaxf(ratio, 1.0f);
  const float support = 2.0f * scale;
  const float center = (static_cast<float>(py) + 0.5f) * ratio;
  const int top = max(0, static_cast<int>(floorf(center - support)));
  const int bot = min(static_cast<int>(orig_h) - 1, static_cast<int>(ceilf(center + support)));

  float rgb[3] = {0.0f, 0.0f, 0.0f};
  float wsum = 0.0f;
  for (int iy = top; iy <= bot; ++iy) {
    const float w = catmull_rom((static_cast<float>(iy) + 0.5f - center) / scale);
    if (w == 0.0f) continue;
    const std::size_t p = (static_cast<std::size_t>(iy) * target_w + px) * 3u;
    rgb[0] += w * h_rgb[p];
    rgb[1] += w * h_rgb[p + 1];
    rgb[2] += w * h_rgb[p + 2];
    wsum += w;
  }
  const float inv = (wsum != 0.0f) ? (1.0f / wsum) : 0.0f;

  const std::uint32_t grid_w = target_w / ps;
  const std::uint32_t patch_idx = (py / ps) * grid_w + (px / ps);
  const std::uint32_t ly = py % ps;
  const std::uint32_t lx = px % ps;
  const std::size_t ps2 = static_cast<std::size_t>(ps) * ps;
  const std::size_t patch_dim = 3u * tp * ps2;
  const std::size_t base = static_cast<std::size_t>(patch_idx) * patch_dim;

#pragma unroll
  for (int c = 0; c < 3; ++c) {
    // Round to nearest u8 to match PIL/image::resize u8 intermediate before SigLIP norm
    const float u8_val = rintf(fminf(fmaxf(rgb[c] * inv, 0.0f), 255.0f));
    const __nv_bfloat16 norm = f2bf((u8_val * (1.0f / 255.0f) - 0.5f) * 2.0f);
    for (std::uint32_t t = 0; t < tp; ++t) {
      patches[base + c * tp * ps2 + t * ps2 + ly * ps + lx] = norm;
    }
  }
}

// Fast-path direct patchify when `orig_w == target_w && orig_h == target_h` (zero resize!)
__global__ void vision_direct_patchify_kernel(const std::uint8_t* __restrict__ src,
                                              __nv_bfloat16* __restrict__ patches,
                                              std::uint32_t w, std::uint32_t h, std::uint32_t ps,
                                              std::uint32_t tp) {
  const std::uint32_t px = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t py = blockIdx.y * blockDim.y + threadIdx.y;
  if (px >= w || py >= h) return;

  const std::size_t p = (static_cast<std::size_t>(py) * w + px) * 3u;
  const std::uint32_t grid_w = w / ps;
  const std::uint32_t patch_idx = (py / ps) * grid_w + (px / ps);
  const std::uint32_t ly = py % ps;
  const std::uint32_t lx = px % ps;
  const std::size_t ps2 = static_cast<std::size_t>(ps) * ps;
  const std::size_t patch_dim = 3u * tp * ps2;
  const std::size_t base = static_cast<std::size_t>(patch_idx) * patch_dim;

#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const __nv_bfloat16 norm = f2bf((static_cast<float>(src[p + c]) * (1.0f / 255.0f) - 0.5f) * 2.0f);
    for (std::uint32_t t = 0; t < tp; ++t) {
      patches[base + c * tp * ps2 + t * ps2 + ly * ps + lx] = norm;
    }
  }
}

// GPU bilinear interpolation of learned `pos_embed` [grid_n * grid_n, H] -> [grid_h * grid_w, H]
__global__ void vision_pos_embed_interp_kernel(const __nv_bfloat16* __restrict__ pos_embed,
                                               __nv_bfloat16* __restrict__ out,
                                               std::uint32_t grid_n, std::uint32_t grid_h,
                                               std::uint32_t grid_w, std::uint32_t H) {
  const std::uint32_t patch = blockIdx.x;
  if (patch >= grid_h * grid_w) return;
  const std::uint32_t gh = patch / grid_w;
  const std::uint32_t gw = patch % grid_w;

  const float denom_h = static_cast<float>(grid_h > 1u ? (grid_h - 1u) : 1u);
  const float denom_w = static_cast<float>(grid_w > 1u ? (grid_w - 1u) : 1u);
  const float fy = (grid_h <= 1u) ? 0.0f : (static_cast<float>(gh) * (grid_n - 1u) / denom_h);
  const float fx = (grid_w <= 1u) ? 0.0f : (static_cast<float>(gw) * (grid_n - 1u) / denom_w);
  const int yf = static_cast<int>(floorf(fy));
  const int xf = static_cast<int>(floorf(fx));
  const int yc = min(yf + 1, static_cast<int>(grid_n) - 1);
  const int xc = min(xf + 1, static_cast<int>(grid_n) - 1);
  const float dy = fy - static_cast<float>(yf);
  const float dx = fx - static_cast<float>(xf);

  const float w00 = (1.0f - dy) * (1.0f - dx);
  const float w01 = (1.0f - dy) * dx;
  const float w10 = dy * (1.0f - dx);
  const float w11 = dy * dx;

  const std::size_t i00 = (static_cast<std::size_t>(yf) * grid_n + xf) * H;
  const std::size_t i01 = (static_cast<std::size_t>(yf) * grid_n + xc) * H;
  const std::size_t i10 = (static_cast<std::size_t>(yc) * grid_n + xf) * H;
  const std::size_t i11 = (static_cast<std::size_t>(yc) * grid_n + xc) * H;
  __nv_bfloat16* dst = out + static_cast<std::size_t>(patch) * H;

  for (std::uint32_t k = threadIdx.x; k < H; k += blockDim.x) {
    const float v = w00 * bf2f(pos_embed[i00 + k]) + w01 * bf2f(pos_embed[i01 + k]) +
                    w10 * bf2f(pos_embed[i10 + k]) + w11 * bf2f(pos_embed[i11 + k]);
    dst[k] = f2bf(v);
  }
}

// GPU 2D ViT rotary cos/sin table: `[row_freq(18); col_freq(18); row_freq(18); col_freq(18)]`
// Matching HF Qwen3-VL `rot_pos_emb` (theta = 10000.0, inv_freq_k = 1 / 10000^(2k / (head_dim/2))).
__global__ void vision_rope_cossin_kernel(__nv_bfloat16* __restrict__ cos_out,
                                          __nv_bfloat16* __restrict__ sin_out,
                                          std::uint32_t grid_h, std::uint32_t grid_w,
                                          std::uint32_t head_dim) {
  const std::uint32_t patch = blockIdx.x;
  const std::uint32_t inv_n = head_dim >> 2;  // 18 for head_dim=72
  const std::uint32_t half = head_dim >> 1;   // 36
  if (patch >= grid_h * grid_w) return;
  const std::uint32_t k = threadIdx.x;
  if (k >= inv_n) return;

  const float row = static_cast<float>(patch / grid_w);
  const float col = static_cast<float>(patch % grid_w);
  const float inv_freq = 1.0f / powf(10000.0f, static_cast<float>(2u * k) / static_cast<float>(half));
  float rs, rc, cs, cc;
  sincosf(row * inv_freq, &rs, &rc);
  sincosf(col * inv_freq, &cs, &cc);

  const std::size_t off = static_cast<std::size_t>(patch) * head_dim;
  const __nv_bfloat16 rcb = f2bf(rc), rsb = f2bf(rs);
  const __nv_bfloat16 ccb = f2bf(cc), csb = f2bf(cs);
  cos_out[off + k] = rcb;
  sin_out[off + k] = rsb;
  cos_out[off + inv_n + k] = ccb;
  sin_out[off + inv_n + k] = csb;
  cos_out[off + half + k] = rcb;
  sin_out[off + half + k] = rsb;
  cos_out[off + half + inv_n + k] = ccb;
  sin_out[off + half + inv_n + k] = csb;
}

__global__ void __launch_bounds__(256) vision_layer_norm_to_kernel(
    const __nv_bfloat16* src, __nv_bfloat16* dst, const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b, std::uint32_t N, std::uint32_t D, float eps) {
  const std::uint32_t row = blockIdx.x;
  if (row >= N) return;
  const __nv_bfloat16* s = src + static_cast<std::size_t>(row) * D;
  __nv_bfloat16* d = dst + static_cast<std::size_t>(row) * D;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  __shared__ float red[32];
  __shared__ float stat;

  for (std::uint32_t v = warp; v < 32u; v += 8u) {
    float sum = 0.0f;
    for (std::uint32_t i = v * 32u + lane; i < D; i += 1024u) sum += bf2f(s[i]);
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0u) red[v] = sum;
  }
  __syncthreads();
  if (warp == 0u) {
    float sum = red[lane];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0u) stat = sum / static_cast<float>(D);
  }
  __syncthreads();
  const float mean_val = stat;
  __syncthreads();

  for (std::uint32_t v = warp; v < 32u; v += 8u) {
    float var = 0.0f;
    for (std::uint32_t i = v * 32u + lane; i < D; i += 1024u) {
      const float diff = bf2f(s[i]) - mean_val;
      var += diff * diff;
    }
    for (int off = 16; off > 0; off >>= 1) var += __shfl_down_sync(0xffffffffu, var, off);
    if (lane == 0u) red[v] = var;
  }
  __syncthreads();
  if (warp == 0u) {
    float var = red[lane];
    for (int off = 16; off > 0; off >>= 1) var += __shfl_down_sync(0xffffffffu, var, off);
    if (lane == 0u) stat = rsqrtf(var / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_std = stat;

  for (std::uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
    const float val = (bf2f(s[i]) - mean_val) * inv_std * bf2f(w[i]) + bf2f(b[i]);
    d[i] = f2bf(val);
  }
}

__global__ void vision_add_inplace_kernel(__nv_bfloat16* __restrict__ dst,
                                          const __nv_bfloat16* __restrict__ src,
                                          std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = f2bf(bf2f(dst[i]) + bf2f(src[i]));
}

// PyTorch tanh-approximation GELU (`gelu_pytorch_tanh`) matching Qwen3.5/3.8 ViT
__global__ void vision_gelu_tanh_kernel(__nv_bfloat16* __restrict__ x, std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = bf2f(x[i]);
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  const float inner = kSqrt2OverPi * (v + kCoeff * v * v * v);
  x[i] = f2bf(0.5f * v * (1.0f + tanhf(inner)));
}

__global__ void vit_rope_deinterleave_kernel(const __nv_bfloat16* __restrict__ QKV,
                                             __nv_bfloat16* __restrict__ Qr,
                                             __nv_bfloat16* __restrict__ Kr,
                                             const __nv_bfloat16* __restrict__ rope_cos,
                                             const __nv_bfloat16* __restrict__ rope_sin,
                                             std::uint32_t seq, std::uint32_t H, std::uint32_t D) {
  const std::uint32_t h = blockIdx.y;
  const std::uint32_t lin = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= H || lin >= seq * D) return;
  const std::uint32_t tok = lin / D;
  const std::uint32_t d = lin % D;
  const std::uint32_t half_D = D >> 1;

  const std::size_t stride_qkv = 3u * static_cast<std::size_t>(H) * D;
  const __nv_bfloat16* Q_row = QKV + static_cast<std::size_t>(tok) * stride_qkv + h * D;
  const __nv_bfloat16* K_row = QKV + static_cast<std::size_t>(tok) * stride_qkv + H * D + h * D;

  const float cos_v = bf2f(rope_cos[static_cast<std::size_t>(tok) * D + d]);
  const float sin_v = bf2f(rope_sin[static_cast<std::size_t>(tok) * D + d]);

  const float qv = bf2f(Q_row[d]);
  const float qpart = (d < half_D) ? bf2f(Q_row[d + half_D]) : bf2f(Q_row[d - half_D]);
  const float qrot = (d < half_D) ? -qpart : qpart;
  const float kv = bf2f(K_row[d]);
  const float kpart = (d < half_D) ? bf2f(K_row[d + half_D]) : bf2f(K_row[d - half_D]);
  const float krot = (d < half_D) ? -kpart : kpart;

  const std::size_t hc =
      static_cast<std::size_t>(h) * seq * D + static_cast<std::size_t>(tok) * D + d;
  Qr[hc] = f2bf(qv * cos_v + qrot * sin_v);
  Kr[hc] = f2bf(kv * cos_v + krot * sin_v);
}

#define VIT_FA_D 72
#define VIT_FA_DP 80
#define VIT_FA_BM 64
#define VIT_FA_BN 64
#define VIT_FA_KSTRIDE (VIT_FA_DP + 8)
#define VIT_FA_VSTRIDE (VIT_FA_BN + 8)

__device__ __forceinline__ void vit_mma_bf16(float c[4], const unsigned int a[4], unsigned int b0,
                                             unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned int vit_pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<unsigned int*>(&v);
}

__global__ void __launch_bounds__(128) vit_flash_attention_d72_kernel(
    const __nv_bfloat16* __restrict__ Qr, const __nv_bfloat16* __restrict__ Kr,
    const __nv_bfloat16* __restrict__ QKV, __nv_bfloat16* __restrict__ O, std::uint32_t seq,
    std::uint32_t H) {
  __shared__ __align__(16) __nv_bfloat16 s_k[VIT_FA_BN][VIT_FA_KSTRIDE];
  __shared__ __align__(16) __nv_bfloat16 s_vt[VIT_FA_D][VIT_FA_VSTRIDE];
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t hidden = H * VIT_FA_D;
  const std::size_t qkv_stride = 3u * static_cast<std::size_t>(hidden);
  const __nv_bfloat16* q_base = Qr + static_cast<std::size_t>(head) * seq * VIT_FA_D;
  const __nv_bfloat16* k_base = Kr + static_cast<std::size_t>(head) * seq * VIT_FA_D;
  const __nv_bfloat16* v_base = QKV + 2u * static_cast<std::size_t>(hidden) + head * VIT_FA_D;
  const std::uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const std::uint32_t group = lane >> 2, quad = lane & 3u;
  const std::uint32_t r0 = blockIdx.x * VIT_FA_BM + warp * 16u + group, r1 = r0 + 8u;

  unsigned int qa[5][4];
#pragma unroll
  for (int ks = 0; ks < 5; ++ks) {
    const std::uint32_t c0 = ks * 16u + quad * 2u, c1 = c0 + 8u;
    const bool v0 = c0 < VIT_FA_D, v1 = c1 < VIT_FA_D;
    qa[ks][0] = (r0 < seq && v0)
                    ? *reinterpret_cast<const unsigned int*>(q_base + static_cast<std::size_t>(r0) * VIT_FA_D + c0)
                    : 0u;
    qa[ks][1] = (r1 < seq && v0)
                    ? *reinterpret_cast<const unsigned int*>(q_base + static_cast<std::size_t>(r1) * VIT_FA_D + c0)
                    : 0u;
    qa[ks][2] = (r0 < seq && v1)
                    ? *reinterpret_cast<const unsigned int*>(q_base + static_cast<std::size_t>(r0) * VIT_FA_D + c1)
                    : 0u;
    qa[ks][3] = (r1 < seq && v1)
                    ? *reinterpret_cast<const unsigned int*>(q_base + static_cast<std::size_t>(r1) * VIT_FA_D + c1)
                    : 0u;
  }
  for (std::uint32_t key = threadIdx.x; key < VIT_FA_BN; key += 128u) {
    *reinterpret_cast<uint4*>(&s_k[key][VIT_FA_D]) = make_uint4(0, 0, 0, 0);
  }

  const float scale_log2 = rsqrtf(static_cast<float>(VIT_FA_D)) * 1.4426950408889634f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
  float o[9][4];
#pragma unroll
  for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;

  for (std::uint32_t kv0 = 0; kv0 < seq; kv0 += VIT_FA_BN) {
    __syncthreads();
    for (std::uint32_t c = threadIdx.x; c < VIT_FA_BN * (VIT_FA_D / 8u); c += 128u) {
      const std::uint32_t key = c / (VIT_FA_D / 8u), d = (c % (VIT_FA_D / 8u)) * 8u;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
      if (kv0 + key < seq) {
        kv = *reinterpret_cast<const uint4*>(k_base + static_cast<std::size_t>(kv0 + key) * VIT_FA_D + d);
        vv = *reinterpret_cast<const uint4*>(v_base + static_cast<std::size_t>(kv0 + key) * qkv_stride + d);
      }
      *reinterpret_cast<uint4*>(&s_k[key][d]) = kv;
      const auto* v8 = reinterpret_cast<const __nv_bfloat16*>(&vv);
#pragma unroll
      for (int e = 0; e < 8; ++e) s_vt[d + e][key] = v8[e];
    }
    __syncthreads();

    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
      const __nv_bfloat16* krow = s_k[nt * 8 + group];
#pragma unroll
      for (int ks = 0; ks < 5; ++ks) {
        vit_mma_bf16(s[nt], qa[ks], *reinterpret_cast<const unsigned int*>(krow + ks * 16 + quad * 2),
                     *reinterpret_cast<const unsigned int*>(krow + ks * 16 + 8 + quad * 2));
      }
    }

    float t0 = m0, t1 = m1;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const std::uint32_t key = kv0 + nt * 8u + quad * 2u;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const bool valid = (key + j < seq);
        s[nt][j] = valid ? s[nt][j] * scale_log2 : -INFINITY;
        s[nt][2 + j] = valid ? s[nt][2 + j] * scale_log2 : -INFINITY;
        t0 = fmaxf(t0, s[nt][j]);
        t1 = fmaxf(t1, s[nt][2 + j]);
      }
    }
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
      t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, off));
      t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, off));
    }
    const float alpha0 = exp2f(m0 - t0), alpha1 = exp2f(m1 - t1);
    m0 = t0;
    m1 = t1;
    l0 *= alpha0;
    l1 *= alpha1;
#pragma unroll
    for (int dt = 0; dt < 9; ++dt) {
      o[dt][0] *= alpha0;
      o[dt][1] *= alpha0;
      o[dt][2] *= alpha1;
      o[dt][3] *= alpha1;
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s[nt][0] = exp2f(s[nt][0] - m0);
      s[nt][1] = exp2f(s[nt][1] - m0);
      s[nt][2] = exp2f(s[nt][2] - m1);
      s[nt][3] = exp2f(s[nt][3] - m1);
      l0 += s[nt][0] + s[nt][1];
      l1 += s[nt][2] + s[nt][3];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned int pa[4] = {
          vit_pack_bf16(s[2 * j][0], s[2 * j][1]),
          vit_pack_bf16(s[2 * j][2], s[2 * j][3]),
          vit_pack_bf16(s[2 * j + 1][0], s[2 * j + 1][1]),
          vit_pack_bf16(s[2 * j + 1][2], s[2 * j + 1][3]),
      };
#pragma unroll
      for (int dt = 0; dt < 9; ++dt) {
        const __nv_bfloat16* vrow = s_vt[dt * 8 + group];
        vit_mma_bf16(o[dt], pa, *reinterpret_cast<const unsigned int*>(vrow + j * 16 + quad * 2),
                     *reinterpret_cast<const unsigned int*>(vrow + j * 16 + 8 + quad * 2));
      }
    }
  }

#pragma unroll
  for (int off = 1; off < 4; off <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, off);
    l1 += __shfl_xor_sync(0xffffffffu, l1, off);
  }
  const float inv0 = 1.0f / l0, inv1 = 1.0f / l1;
#pragma unroll
  for (int dt = 0; dt < 9; ++dt) {
    const std::uint32_t col = head * VIT_FA_D + dt * 8u + quad * 2u;
    if (r0 < seq) {
      *reinterpret_cast<__nv_bfloat162*>(O + static_cast<std::size_t>(r0) * hidden + col) =
          __floats2bfloat162_rn(o[dt][0] * inv0, o[dt][1] * inv0);
    }
    if (r1 < seq) {
      *reinterpret_cast<__nv_bfloat162*>(O + static_cast<std::size_t>(r1) * hidden + col) =
          __floats2bfloat162_rn(o[dt][2] * inv1, o[dt][3] * inv1);
    }
  }
}

__global__ void vision_spatial_merge_kernel(const __nv_bfloat16* __restrict__ src,
                                            __nv_bfloat16* __restrict__ dst, std::uint32_t grid_h,
                                            std::uint32_t grid_w, std::uint32_t D,
                                            std::uint32_t m) {
  const std::uint32_t out_idx = blockIdx.x;
  const std::uint32_t m2 = m * m;
  const std::uint32_t out_gh = grid_h / m;
  const std::uint32_t out_gw = grid_w / m;
  if (out_idx >= out_gh * out_gw) return;

  const std::uint32_t oh = out_idx / out_gw;
  const std::uint32_t ow = out_idx % out_gw;
  for (std::uint32_t pi = threadIdx.x; pi < m2 * D; pi += blockDim.x) {
    const std::uint32_t p_local = pi / D;
    const std::uint32_t d = pi % D;
    const std::uint32_t ph = oh * m + p_local / m;
    const std::uint32_t pw = ow * m + p_local % m;
    dst[static_cast<std::size_t>(out_idx) * (m2 * D) + pi] =
        src[(static_cast<std::size_t>(ph) * grid_w + pw) * D + d];
  }
}

// ── Cached cuBLASLt BF16 & FP8 + fused bias / optional beta=1 residual GEMM ────
struct VisPlanKey {
  std::uint8_t kind;  // bit0: 0=BF16, 1=FP8; bit1: has_bias; bit2: has_beta
  std::uint32_t M;
  std::uint32_t N;
  std::uint32_t K;
  bool operator==(const VisPlanKey& o) const {
    return kind == o.kind && M == o.M && N == o.N && K == o.K;
  }
};

struct VisPlan {
  VisPlanKey key{};
  cublasLtMatmulDesc_t desc{nullptr};
  cublasLtMatrixLayout_t la{nullptr};
  cublasLtMatrixLayout_t lb{nullptr};
  cublasLtMatrixLayout_t lc{nullptr};
  cublasLtMatmulAlgo_t algo{};
};

struct VisLtCtx {
  std::mutex mu;
  bool init{false};
  bool ok{false};
  cublasLtHandle_t handle{nullptr};
  void* ws{nullptr};
  std::vector<VisPlan> plans;
  static constexpr std::size_t kWs = 16ull * 1024ull * 1024ull;

  void clear_plans() {
    for (auto& pl : plans) {
      if (pl.lc) cublasLtMatrixLayoutDestroy(pl.lc);
      if (pl.lb) cublasLtMatrixLayoutDestroy(pl.lb);
      if (pl.la) cublasLtMatrixLayoutDestroy(pl.la);
      if (pl.desc) cublasLtMatmulDescDestroy(pl.desc);
    }
    plans.clear();
  }

  bool ensure() {
    std::lock_guard<std::mutex> lk(mu);
    if (init) return ok;
    init = true;
    if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) return false;
    if (cudaMalloc(&ws, kWs) != cudaSuccess) {
      cublasLtDestroy(handle);
      handle = nullptr;
      return false;
    }
    ok = true;
    return true;
  }

  ~VisLtCtx() {
    clear_plans();
    if (ws) cudaFree(ws);
    if (handle) cublasLtDestroy(handle);
  }
};

VisLtCtx& vis_lt_ctx() {
  static VisLtCtx ctx;
  return ctx;
}

// ── On-GPU BF16 weight -> FP8 E4M3 quantizer (exact per-tensor amax / 448) ──
__global__ void vis_weight_amax_kernel(const __nv_bfloat16* __restrict__ w,
                                       unsigned int* __restrict__ amax_u32, std::size_t n) {
  float local = 0.0f;
  const std::size_t n4 = n >> 3;
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const uint4 v = w4[i];
    const unsigned int a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[k]));
      local = fmaxf(local, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    local = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, off));
  }
  if ((threadIdx.x & 31u) == 0u && local > 0.0f) {
    atomicMax(amax_u32, __float_as_uint(local));
  }
}

__global__ void vis_weight_quant_fp8_kernel(const __nv_bfloat16* __restrict__ w,
                                            unsigned char* __restrict__ out,
                                            const float* __restrict__ amax_in, std::size_t n) {
  const float amax = *amax_in;
  const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
  const std::size_t n4 = n >> 3;
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  uint2* o2 = reinterpret_cast<uint2*>(out);
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const uint4 v = w4[i];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    unsigned short p0, p1, p2, p3;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p0) : "f"(f0.y * inv), "f"(f0.x * inv));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p1) : "f"(f1.y * inv), "f"(f1.x * inv));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p2) : "f"(f2.y * inv), "f"(f2.x * inv));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p3) : "f"(f3.y * inv), "f"(f3.x * inv));
    o2[i] = make_uint2(static_cast<unsigned int>(p0) | (static_cast<unsigned int>(p1) << 16),
                       static_cast<unsigned int>(p2) | (static_cast<unsigned int>(p3) << 16));
  }
}

__global__ void vis_weight_finalize_scale_kernel(float* __restrict__ scale_io) {
  const float amax = *scale_io;
  *scale_io = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
}

// ── Vectorized LayerNorm -> Unit-FP8 E4M3 (`D % 8 == 0`, 144 threads for H=1152) ──
__global__ void __launch_bounds__(256) vision_layer_norm_fp8_kernel(
    const __nv_bfloat16* __restrict__ src, unsigned char* __restrict__ dst_fp8,
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b, std::uint32_t N,
    std::uint32_t D, float eps) {
  const std::uint32_t row = blockIdx.x;
  if (row >= N) return;
  const std::uint32_t n8 = D >> 3;
  const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<std::size_t>(row) * D);
  uint2* d2 = reinterpret_cast<uint2*>(dst_fp8 + static_cast<std::size_t>(row) * D);
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  const uint4* b4 = reinterpret_cast<const uint4*>(b);

  float sum = 0.0f;
  float sum2 = 0.0f;
  // Cache row in registers when D <= 2048 (for ViT H=1152, n8=144 <= 256 -> 1 uint4 per thread!)
  uint4 cached = make_uint4(0u, 0u, 0u, 0u);
  const bool active = (threadIdx.x < n8);
  if (active) {
    cached = s4[threadIdx.x];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cached.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cached.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cached.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cached.w));
    sum = (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
    sum2 = (f0.x * f0.x + f0.y * f0.y) + (f1.x * f1.x + f1.y * f1.y) +
           (f2.x * f2.x + f2.y * f2.y) + (f3.x * f3.x + f3.y * f3.y);
  }
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
    sum2 += __shfl_xor_sync(0xffffffffu, sum2, off);
  }
  __shared__ float s_sum[8];
  __shared__ float s_sum2[8];
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  if (lane == 0u) {
    s_sum[warp] = sum;
    s_sum2[warp] = sum2;
  }
  __syncthreads();
  if (warp == 0u) {
    float a = (lane < 8u) ? s_sum[lane] : 0.0f;
    float a2 = (lane < 8u) ? s_sum2[lane] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) {
      a += __shfl_xor_sync(0xffffffffu, a, off);
      a2 += __shfl_xor_sync(0xffffffffu, a2, off);
    }
    if (lane == 0u) {
      const float mean = a / static_cast<float>(D);
      const float var = fmaxf(0.0f, a2 / static_cast<float>(D) - mean * mean);
      s_sum[0] = mean;
      s_sum2[0] = rsqrtf(var + eps);
    }
  }
  __syncthreads();
  const float mean = s_sum[0];
  const float inv_std = s_sum2[0];

  if (active) {
    const uint4 wv = w4[threadIdx.x];
    const uint4 bv = b4[threadIdx.x];
    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cached.x));
    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cached.y));
    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cached.z));
    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cached.w));
    const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
    const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
    const float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
    const float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
    const float2 c2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.z));
    const float2 c3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.w));
    unsigned short p0, p1, p2, p3;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                 : "=h"(p0)
                 : "f"((x0.y - mean) * inv_std * g0.y + c0.y),
                   "f"((x0.x - mean) * inv_std * g0.x + c0.x));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                 : "=h"(p1)
                 : "f"((x1.y - mean) * inv_std * g1.y + c1.y),
                   "f"((x1.x - mean) * inv_std * g1.x + c1.x));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                 : "=h"(p2)
                 : "f"((x2.y - mean) * inv_std * g2.y + c2.y),
                   "f"((x2.x - mean) * inv_std * g2.x + c2.x));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                 : "=h"(p3)
                 : "f"((x3.y - mean) * inv_std * g3.y + c3.y),
                   "f"((x3.x - mean) * inv_std * g3.x + c3.x));
    d2[threadIdx.x] =
        make_uint2(static_cast<unsigned int>(p0) | (static_cast<unsigned int>(p1) << 16),
                   static_cast<unsigned int>(p2) | (static_cast<unsigned int>(p3) << 16));
  }
}

__device__ __forceinline__ float vis_gelu_f32(float v) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  return 0.5f * v * (1.0f + tanhf(kSqrt2OverPi * (v + kCoeff * v * v * v)));
}

__global__ void vision_gelu_tanh_fp8_kernel(const __nv_bfloat16* __restrict__ x,
                                            unsigned char* __restrict__ dst_fp8, std::uint32_t n8) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n8) return;
  const uint4 v = reinterpret_cast<const uint4*>(x)[i];
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
  const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
  unsigned short p0, p1, p2, p3;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p0) : "f"(vis_gelu_f32(f0.y)), "f"(vis_gelu_f32(f0.x)));
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p1) : "f"(vis_gelu_f32(f1.y)), "f"(vis_gelu_f32(f1.x)));
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p2) : "f"(vis_gelu_f32(f2.y)), "f"(vis_gelu_f32(f2.x)));
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p3) : "f"(vis_gelu_f32(f3.y)), "f"(vis_gelu_f32(f3.x)));
  reinterpret_cast<uint2*>(dst_fp8)[i] =
      make_uint2(static_cast<unsigned int>(p0) | (static_cast<unsigned int>(p1) << 16),
                 static_cast<unsigned int>(p2) | (static_cast<unsigned int>(p3) << 16));
}

__global__ void vision_bf16_to_fp8_kernel(const __nv_bfloat16* __restrict__ src,
                                          unsigned char* __restrict__ dst_fp8, std::uint32_t n8) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n8) return;
  const uint4 v = reinterpret_cast<const uint4*>(src)[i];
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
  const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
  unsigned short p0, p1, p2, p3;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p0) : "f"(f0.y), "f"(f0.x));
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p1) : "f"(f1.y), "f"(f1.x));
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p2) : "f"(f2.y), "f"(f2.x));
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p3) : "f"(f3.y), "f"(f3.x));
  reinterpret_cast<uint2*>(dst_fp8)[i] =
      make_uint2(static_cast<unsigned int>(p0) | (static_cast<unsigned int>(p1) << 16),
                 static_cast<unsigned int>(p2) | (static_cast<unsigned int>(p3) << 16));
}

// ── Unit-FP8 E4M3 TC ViT FlashAttention (HD=72, D_PAD=96, D_SMEM=128) ───────
__device__ __forceinline__ unsigned int vit_swz128B(unsigned int r, unsigned int j) {
  return j ^ (r & 7u);
}

__device__ __forceinline__ unsigned int vit_pack_e4m3x4(float f0, float f1, float f2, float f3) {
  unsigned short h0, h1;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h0) : "f"(f1), "f"(f0));
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h1) : "f"(f3), "f"(f2));
  return (static_cast<unsigned int>(h1) << 16) | static_cast<unsigned int>(h0);
}

__device__ __forceinline__ void vit_mma_e4m3(float (&d)[4], unsigned int a0, unsigned int a1,
                                             unsigned int a2, unsigned int a3, unsigned int b0,
                                             unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void vit_ldsm_x4(const void* row, unsigned int& r0, unsigned int& r1,
                                            unsigned int& r2, unsigned int& r3) {
  const unsigned int a = static_cast<unsigned int>(__cvta_generic_to_shared(row));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void vit_ldsm_x4_t(const void* row, unsigned int& r0, unsigned int& r1,
                                              unsigned int& r2, unsigned int& r3) {
  const unsigned int a = static_cast<unsigned int>(__cvta_generic_to_shared(row));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void vit_cp16_ca(void* dst, const void* src, bool pred) {
  const unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
               :: "r"(d), "l"(src), "r"(pred ? 16u : 0u));
}

// 1 warp per (tok, head): applies 2D RoPE to Q & K (d=72) and writes padded [H, seq, 96] E4M3 Q, K, V
// plus per-row Q scale qs[H, seq] = (amax_q / 448) * rsqrt(72) * log2(e).
__global__ void __launch_bounds__(128) vit_rope_quant_fp8_kernel(
    const __nv_bfloat16* __restrict__ QKV, unsigned char* __restrict__ Qr_fp8,
    unsigned char* __restrict__ Kr_fp8, unsigned char* __restrict__ Vr_fp8,
    float* __restrict__ qs_out, const __nv_bfloat16* __restrict__ rope_cos,
    const __nv_bfloat16* __restrict__ rope_sin, std::uint32_t seq, std::uint32_t H) {
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t tok = blockIdx.x * 4u + warp;
  const std::uint32_t h = blockIdx.y;
  if (tok >= seq || h >= H) return;

  const std::size_t hidden = static_cast<std::size_t>(H) * 72u;
  const std::size_t stride_qkv = 3u * hidden;
  const __nv_bfloat16* Q_row = QKV + static_cast<std::size_t>(tok) * stride_qkv + h * 72u;
  const __nv_bfloat16* K_row = Q_row + hidden;
  const __nv_bfloat16* V_row = K_row + hidden;
  const __nv_bfloat16* c_row = rope_cos + static_cast<std::size_t>(tok) * 72u;
  const __nv_bfloat16* s_row = rope_sin + static_cast<std::size_t>(tok) * 72u;

  // Each lane handles up to 3 positions: d0 = lane (0..31), d1 = lane+32 (32..63), d2 = lane+64 (64..71)
  auto rot_val = [&](const __nv_bfloat16* row, int d) -> float {
    const float v = bf2f(row[d]);
    const float p = (d < 36) ? -bf2f(row[d + 36]) : bf2f(row[d - 36]);
    return v * bf2f(c_row[d]) + p * bf2f(s_row[d]);
  };
  const float q0 = rot_val(Q_row, static_cast<int>(lane));
  const float q1 = rot_val(Q_row, static_cast<int>(lane + 32u));
  const float q2 = (lane < 8u) ? rot_val(Q_row, static_cast<int>(lane + 64u)) : 0.0f;

  float amax = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fabsf(q2));
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float inv_q = (amax > 0.0f) ? (448.0f / amax) : 0.0f;

  const std::size_t base = (static_cast<std::size_t>(h) * seq + tok) * 96u;
  if (lane == 0u) {
    constexpr float kFactor = (1.0f / 448.0f) * 0.11785113019775793f * 1.4426950408889634f;
    qs_out[static_cast<std::size_t>(h) * seq + tok] = amax * kFactor;
  }

  Qr_fp8[base + lane] = __nv_fp8_e4m3(q0 * inv_q).__x;
  Qr_fp8[base + lane + 32u] = __nv_fp8_e4m3(q1 * inv_q).__x;
  Qr_fp8[base + lane + 64u] = (lane < 8u) ? __nv_fp8_e4m3(q2 * inv_q).__x : 0u;

  const float k0 = rot_val(K_row, static_cast<int>(lane));
  const float k1 = rot_val(K_row, static_cast<int>(lane + 32u));
  const float k2 = (lane < 8u) ? rot_val(K_row, static_cast<int>(lane + 64u)) : 0.0f;
  Kr_fp8[base + lane] = __nv_fp8_e4m3(k0).__x;
  Kr_fp8[base + lane + 32u] = __nv_fp8_e4m3(k1).__x;
  Kr_fp8[base + lane + 64u] = (lane < 8u) ? __nv_fp8_e4m3(k2).__x : 0u;

  Vr_fp8[base + lane] = __nv_fp8_e4m3(bf2f(V_row[lane])).__x;
  Vr_fp8[base + lane + 32u] = __nv_fp8_e4m3(bf2f(V_row[lane + 32u])).__x;
  Vr_fp8[base + lane + 64u] = (lane < 8u) ? __nv_fp8_e4m3(bf2f(V_row[lane + 64u])).__x : 0u;
}

struct VitFp8Smem {
  union {
    struct {
      unsigned char k[2][64][128];
      unsigned char v[2][64][128];
    } kv;
    unsigned char q[128][128];
  };
};

// BR=128 (8 warps = 256 threads, 2 CTAs/SM = 16 warps/SM), BC=64, D_PAD=96 (swizzled in 128B rows!)
__global__ void __launch_bounds__(256, 2) vit_flash_attention_fp8_d72_kernel(
    const unsigned char* __restrict__ Qr_fp8, const unsigned char* __restrict__ Kr_fp8,
    const unsigned char* __restrict__ Vr_fp8, const float* __restrict__ qs_f32,
    unsigned char* __restrict__ O_fp8, std::uint32_t seq, std::uint32_t H) {
  __shared__ __align__(16) VitFp8Smem sm;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t q_start = blockIdx.x * 128u;
  if (q_start >= seq) return;
  const std::uint32_t q_tile_len = min(128u, seq - q_start);

  const unsigned char* q_base = Qr_fp8 + static_cast<std::size_t>(head) * seq * 96u;
  const unsigned char* k_base = Kr_fp8 + static_cast<std::size_t>(head) * seq * 96u;
  const unsigned char* v_base = Vr_fp8 + static_cast<std::size_t>(head) * seq * 96u;
  const float* qs_base = qs_f32 + static_cast<std::size_t>(head) * seq;

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int grp = lane >> 2;
  const unsigned int tq = lane & 3u;

  // Load 128 x 96B (768 chunks of 16B) of Q into sm.q using swz128B (3 chunks/thread!)
  for (unsigned int i = tid; i < 128u * 6u; i += 256u) {
    const unsigned int r = i / 6u;
    const unsigned int c16 = i % 6u;
    const bool valid = (r < q_tile_len);
    uint4 v = valid ? *reinterpret_cast<const uint4*>(
                          q_base + static_cast<std::size_t>(q_start + r) * 96u + c16 * 16u)
                    : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sm.q[r][16u * vit_swz128B(r, c16)]) = v;
  }
  __syncthreads();

  unsigned int qf[3][4];
#pragma unroll
  for (unsigned int ks = 0u; ks < 3u; ++ks) {
    const unsigned int rl = warp * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
    const unsigned int j = 2u * ks + (lane >> 4);
    vit_ldsm_x4(&sm.q[rl][16u * vit_swz128B(rl, j)], qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3]);
  }
  const unsigned int row0 = warp * 16u + grp;
  const unsigned int row1 = row0 + 8u;
  const float qs0 = (row0 < q_tile_len) ? qs_base[q_start + row0] : 0.0f;
  const float qs1 = (row1 < q_tile_len) ? qs_base[q_start + row1] : 0.0f;
  __syncthreads();

  auto issue_kv = [&](unsigned int kv_s, unsigned int buf) {
    // 64 x 6 = 384 chunks of 16B for K and 384 for V
    for (unsigned int i = tid; i < 64u * 6u; i += 256u) {
      const unsigned int r = i / 6u;
      const unsigned int c16 = i % 6u;
      const unsigned int t = kv_s + r;
      const bool valid = t < seq;
      const std::size_t off = static_cast<std::size_t>(valid ? t : 0u) * 96u + c16 * 16u;
      const unsigned int dst_off = 16u * vit_swz128B(r, c16);
      vit_cp16_ca(&sm.kv.k[buf][r][dst_off], k_base + off, valid);
      vit_cp16_ca(&sm.kv.v[buf][r][dst_off], v_base + off, valid);
    }
    asm volatile("cp.async.commit_group;");
  };

  const unsigned int num_kv_tiles = (seq + 63u) >> 6;
  float m_r0 = -1e30f, m_r1 = -1e30f;
  float l_r0 = 0.0f, l_r1 = 0.0f;
  // 5 np pairs (10 x 8 = 80 cols >= 72!)
  float acc_o[10][4];
#pragma unroll
  for (int i = 0; i < 10; ++i) acc_o[i][0] = acc_o[i][1] = acc_o[i][2] = acc_o[i][3] = 0.0f;

  issue_kv(0u, 0u);
  for (unsigned int kb = 0u; kb < num_kv_tiles; ++kb) {
    const unsigned int buf = kb & 1u;
    const unsigned int kv_s = kb * 64u;
    const bool has_next = (kb + 1u < num_kv_tiles);
    if (has_next) {
      issue_kv((kb + 1u) * 64u, buf ^ 1u);
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    float acc_s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc_s[nt][0] = acc_s[nt][1] = acc_s[nt][2] = acc_s[nt][3] = 0.0f;

#pragma unroll
    for (unsigned int ks = 0u; ks < 3u; ++ks) {
      const unsigned int j0 = 2u * ks;
      const unsigned int j1 = j0 + 1u;
      const unsigned int m = lane >> 3;
      const unsigned int j = (m & 1u) ? j1 : j0;
#pragma unroll
      for (unsigned int h = 0u; h < 4u; ++h) {
        const unsigned int nl = (2u * h + (m >> 1)) * 8u + (lane & 7u);
        unsigned int b0, b1, b2, b3;
        vit_ldsm_x4(&sm.kv.k[buf][nl][16u * vit_swz128B(nl, j)], b0, b1, b2, b3);
        vit_mma_e4m3(acc_s[2u * h], qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1);
        vit_mma_e4m3(acc_s[2u * h + 1u], qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b2, b3);
      }
    }

    const bool full_tile = (kv_s + 64u <= seq);
    float rmax0 = -1e30f, rmax1 = -1e30f;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      if (full_tile) {
        acc_s[nt][0] *= qs0;
        acc_s[nt][1] *= qs0;
        acc_s[nt][2] *= qs1;
        acc_s[nt][3] *= qs1;
      } else {
        const unsigned int kc = static_cast<unsigned int>(nt) * 8u + 2u * tq;
        const bool v0 = (kv_s + kc) < seq;
        const bool v1 = (kv_s + kc + 1u) < seq;
        acc_s[nt][0] = v0 ? (acc_s[nt][0] * qs0) : -1e30f;
        acc_s[nt][1] = v1 ? (acc_s[nt][1] * qs0) : -1e30f;
        acc_s[nt][2] = v0 ? (acc_s[nt][2] * qs1) : -1e30f;
        acc_s[nt][3] = v1 ? (acc_s[nt][3] * qs1) : -1e30f;
      }
      rmax0 = fmaxf(rmax0, fmaxf(acc_s[nt][0], acc_s[nt][1]));
      rmax1 = fmaxf(rmax1, fmaxf(acc_s[nt][2], acc_s[nt][3]));
    }
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

    const float mn0 = fmaxf(m_r0, rmax0);
    if (mn0 != m_r0) {
      const float eo0 = exp2f(m_r0 - mn0);
      l_r0 *= eo0;
#pragma unroll
      for (int i = 0; i < 10; ++i) {
        acc_o[i][0] *= eo0;
        acc_o[i][1] *= eo0;
      }
      m_r0 = mn0;
    }
    const float mn1 = fmaxf(m_r1, rmax1);
    if (mn1 != m_r1) {
      const float eo1 = exp2f(m_r1 - mn1);
      l_r1 *= eo1;
#pragma unroll
      for (int i = 0; i < 10; ++i) {
        acc_o[i][2] *= eo1;
        acc_o[i][3] *= eo1;
      }
      m_r1 = mn1;
    }

    float sum0 = 0.0f, sum1 = 0.0f;
    unsigned int pa[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int n0 = 4 * ks;
      float p0[4], p1[4], p2[4], p3[4];
      p0[0] = exp2f(acc_s[n0 + 0][0] - m_r0); p0[1] = exp2f(acc_s[n0 + 0][1] - m_r0);
      p0[2] = exp2f(acc_s[n0 + 0][2] - m_r1); p0[3] = exp2f(acc_s[n0 + 0][3] - m_r1);
      p1[0] = exp2f(acc_s[n0 + 1][0] - m_r0); p1[1] = exp2f(acc_s[n0 + 1][1] - m_r0);
      p1[2] = exp2f(acc_s[n0 + 1][2] - m_r1); p1[3] = exp2f(acc_s[n0 + 1][3] - m_r1);
      p2[0] = exp2f(acc_s[n0 + 2][0] - m_r0); p2[1] = exp2f(acc_s[n0 + 2][1] - m_r0);
      p2[2] = exp2f(acc_s[n0 + 2][2] - m_r1); p2[3] = exp2f(acc_s[n0 + 2][3] - m_r1);
      p3[0] = exp2f(acc_s[n0 + 3][0] - m_r0); p3[1] = exp2f(acc_s[n0 + 3][1] - m_r0);
      p3[2] = exp2f(acc_s[n0 + 3][2] - m_r1); p3[3] = exp2f(acc_s[n0 + 3][3] - m_r1);
      sum0 += (p0[0] + p0[1]) + (p1[0] + p1[1]) + (p2[0] + p2[1]) + (p3[0] + p3[1]);
      sum1 += (p0[2] + p0[3]) + (p1[2] + p1[3]) + (p2[2] + p2[3]) + (p3[2] + p3[3]);
      pa[ks][0] = vit_pack_e4m3x4(p0[0] * 448.0f, p0[1] * 448.0f, p1[0] * 448.0f, p1[1] * 448.0f);
      pa[ks][1] = vit_pack_e4m3x4(p0[2] * 448.0f, p0[3] * 448.0f, p1[2] * 448.0f, p1[3] * 448.0f);
      pa[ks][2] = vit_pack_e4m3x4(p2[0] * 448.0f, p2[1] * 448.0f, p3[0] * 448.0f, p3[1] * 448.0f);
      pa[ks][3] = vit_pack_e4m3x4(p2[2] * 448.0f, p2[3] * 448.0f, p3[2] * 448.0f, p3[3] * 448.0f);
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
    l_r0 += sum0;
    l_r1 += sum1;

#pragma unroll
    for (unsigned int ks = 0u; ks < 2u; ++ks) {
      const unsigned int vrow = ks * 32u + lane;
#pragma unroll
      for (unsigned int np = 0u; np < 5u; ++np) {
        unsigned int r0, r1, r2, r3;
        vit_ldsm_x4_t(&sm.kv.v[buf][vrow][16u * vit_swz128B(vrow, np)], r0, r1, r2, r3);
        const unsigned int be0 = __byte_perm(r0, r1, 0x6420u);
        const unsigned int be1 = __byte_perm(r2, r3, 0x6420u);
        const unsigned int bo0 = __byte_perm(r0, r1, 0x7531u);
        const unsigned int bo1 = __byte_perm(r2, r3, 0x7531u);
        vit_mma_e4m3(acc_o[2u * np],      pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], be0, be1);
        vit_mma_e4m3(acc_o[2u * np + 1u], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], bo0, bo1);
      }
    }
    if (has_next) __syncthreads();
  }

  // Write directly as Unit-FP8 E4M3 into O_fp8[seq, H * 72] (4 contiguous bytes per lane!)
  const float il0 = (l_r0 > 0.0f) ? ((1.0f / 448.0f) / l_r0) : 0.0f;
  const float il1 = (l_r1 > 0.0f) ? ((1.0f / 448.0f) / l_r1) : 0.0f;
  const std::size_t hidden = static_cast<std::size_t>(H) * 72u;
  if (row0 < q_tile_len) {
    unsigned char* ob0 = O_fp8 + static_cast<std::size_t>(q_start + row0) * hidden + head * 72u;
#pragma unroll
    for (unsigned int np = 0u; np < 5u; ++np) {
      const unsigned int c0 = np * 16u + tq * 4u;
      if (c0 < 72u) {
        *reinterpret_cast<unsigned int*>(ob0 + c0) = vit_pack_e4m3x4(
            acc_o[2u * np][0] * il0, acc_o[2u * np + 1u][0] * il0,
            acc_o[2u * np][1] * il0, acc_o[2u * np + 1u][1] * il0);
      }
    }
  }
  if (row1 < q_tile_len) {
    unsigned char* ob1 = O_fp8 + static_cast<std::size_t>(q_start + row1) * hidden + head * 72u;
#pragma unroll
    for (unsigned int np = 0u; np < 5u; ++np) {
      const unsigned int c0 = np * 16u + tq * 4u;
      if (c0 < 72u) {
        *reinterpret_cast<unsigned int*>(ob1 + c0) = vit_pack_e4m3x4(
            acc_o[2u * np][2] * il1, acc_o[2u * np + 1u][2] * il1,
            acc_o[2u * np][3] * il1, acc_o[2u * np + 1u][3] * il1);
      }
    }
  }
}

}  // namespace

void launch_vision_quant_weight_bf16_to_fp8(const void* w_bf16, void* w_fp8, float* d_scale_out,
                                            std::size_t elems, void* stream) {
  if (elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  cudaMemsetAsync(d_scale_out, 0, sizeof(float), s);
  const std::uint32_t blks = static_cast<std::uint32_t>(
      std::min<std::size_t>((elems / 8u + 255u) / 256u, 512u));
  vis_weight_amax_kernel<<<blks, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(w_bf16), reinterpret_cast<unsigned int*>(d_scale_out),
      elems);
  vis_weight_quant_fp8_kernel<<<blks, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(w_bf16), static_cast<unsigned char*>(w_fp8), d_scale_out,
      elems);
  vis_weight_finalize_scale_kernel<<<1, 1, 0, s>>>(d_scale_out);
}

void launch_vision_resize_patchify_bf16(const std::uint8_t* d_rgb, float* d_tmp_rgb,
                                        void* d_patches_bf16, std::uint32_t orig_w,
                                        std::uint32_t orig_h, std::uint32_t target_w,
                                        std::uint32_t target_h, std::uint32_t patch_size,
                                        std::uint32_t temporal_patch_size, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  dim3 blk(16, 16);
  if (orig_w == target_w && orig_h == target_h) {
    dim3 grd((target_w + 15u) / 16u, (target_h + 15u) / 16u);
    vision_direct_patchify_kernel<<<grd, blk, 0, s>>>(
        d_rgb, static_cast<__nv_bfloat16*>(d_patches_bf16), target_w, target_h, patch_size,
        temporal_patch_size);
    return;
  }
  dim3 grd_h((target_w + 15u) / 16u, (orig_h + 15u) / 16u);
  vision_resize_horiz_kernel<<<grd_h, blk, 0, s>>>(d_rgb, d_tmp_rgb, orig_w, orig_h, target_w);
  dim3 grd_v((target_w + 15u) / 16u, (target_h + 15u) / 16u);
  vision_resize_vert_patchify_kernel<<<grd_v, blk, 0, s>>>(
      d_tmp_rgb, static_cast<__nv_bfloat16*>(d_patches_bf16), orig_h, target_w, target_h,
      patch_size, temporal_patch_size);
}

void launch_vision_pos_and_rope(const void* pos_embed_bf16, void* pos_out_bf16, void* cos_out_bf16,
                                void* sin_out_bf16, std::uint32_t grid_n, std::uint32_t grid_h,
                                std::uint32_t grid_w, std::uint32_t hidden_size,
                                std::uint32_t head_dim, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t P = grid_h * grid_w;
  if (P == 0) return;
  vision_pos_embed_interp_kernel<<<P, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(pos_embed_bf16), static_cast<__nv_bfloat16*>(pos_out_bf16),
      grid_n, grid_h, grid_w, hidden_size);
  vision_rope_cossin_kernel<<<P, 32, 0, s>>>(static_cast<__nv_bfloat16*>(cos_out_bf16),
                                             static_cast<__nv_bfloat16*>(sin_out_bf16), grid_h,
                                             grid_w, head_dim);
}

bool launch_cublaslt_bf16_gemm_bias(const void* a_bf16, const void* b_bf16, const void* bias_bf16,
                                    void* c_bf16, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                                    void* stream, float beta) {
  auto& ctx = vis_lt_ctx();
  if (!ctx.ensure() || M == 0 || N == 0 || K == 0) return false;
  auto s = static_cast<cudaStream_t>(stream);
  const float alpha = 1.0f;
  const VisPlanKey key{static_cast<std::uint8_t>(bias_bf16 ? 2u : 0u), M, N, K};
  {
    std::lock_guard<std::mutex> lk(ctx.mu);
    for (auto& pl : ctx.plans) {
      if (pl.key == key) {
        if (bias_bf16 != nullptr) {
          (void)cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                               &bias_bf16, sizeof(bias_bf16));
        }
        return cublasLtMatmul(ctx.handle, pl.desc, &alpha, b_bf16, pl.la, a_bf16, pl.lb, &beta,
                              c_bf16, pl.lc, c_bf16, pl.lc, &pl.algo, ctx.ws, VisLtCtx::kWs,
                              s) == CUBLAS_STATUS_SUCCESS;
      }
    }
  }

  VisPlan pl{};
  pl.key = key;
  cublasLtMatmulPreference_t pref = nullptr;
  auto destroy_pl = [&]() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (pl.lc) cublasLtMatrixLayoutDestroy(pl.lc);
    if (pl.lb) cublasLtMatrixLayoutDestroy(pl.lb);
    if (pl.la) cublasLtMatrixLayoutDestroy(pl.la);
    if (pl.desc) cublasLtMatmulDescDestroy(pl.desc);
  };
  const cublasOperation_t ta = CUBLAS_OP_T;
  const cublasOperation_t tb = CUBLAS_OP_N;
  const cublasLtEpilogue_t epilogue =
      (bias_bf16 != nullptr) ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
  const cudaDataType_t bias_dt = CUDA_R_16BF;

  if (cublasLtMatmulDescCreate(&pl.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue,
                                     sizeof(epilogue)) != CUBLAS_STATUS_SUCCESS) {
    destroy_pl();
    return false;
  }
  if (bias_bf16 != nullptr) {
    if (cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_bf16,
                                       sizeof(bias_bf16)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dt,
                                       sizeof(bias_dt)) != CUBLAS_STATUS_SUCCESS) {
      destroy_pl();
      return false;
    }
  }
  if (cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_16BF, K, N, K) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_16BF, K, M, K) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&pl.lc, CUDA_R_16BF, N, M, N) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
    destroy_pl();
    return false;
  }
  const std::size_t ws_lim = VisLtCtx::kWs;
  (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &ws_lim, sizeof(ws_lim));
  cublasLtMatmulHeuristicResult_t heur{};
  int ret = 0;
  bool ok = false;
  if (cublasLtMatmulAlgoGetHeuristic(ctx.handle, pl.desc, pl.la, pl.lb, pl.lc, pl.lc, pref, 1,
                                     &heur, &ret) == CUBLAS_STATUS_SUCCESS &&
      ret > 0) {
    pl.algo = heur.algo;
    ok = (cublasLtMatmul(ctx.handle, pl.desc, &alpha, b_bf16, pl.la, a_bf16, pl.lb, &beta, c_bf16,
                         pl.lc, c_bf16, pl.lc, &pl.algo, ctx.ws, VisLtCtx::kWs, s) ==
          CUBLAS_STATUS_SUCCESS);
  }
  cublasLtMatmulPreferenceDestroy(pref);
  pref = nullptr;
  if (ok) {
    std::lock_guard<std::mutex> lk(ctx.mu);
    if (ctx.plans.size() >= 512) ctx.clear_plans();
    ctx.plans.push_back(pl);
  } else {
    destroy_pl();
  }
  return ok;
}

bool launch_cublaslt_fp8_gemm_bias(const void* a_fp8, const float* d_a_scale, const void* b_fp8,
                                   const float* d_b_scale, const void* bias_bf16, void* c_bf16,
                                   std::uint32_t M, std::uint32_t N, std::uint32_t K, void* stream,
                                   float beta) {
  auto& ctx = vis_lt_ctx();
  if (!ctx.ensure() || M == 0 || N == 0 || K == 0) return false;
  auto s = static_cast<cudaStream_t>(stream);
  const float alpha = 1.0f;
  const VisPlanKey key{
      static_cast<std::uint8_t>(1u | (bias_bf16 ? 2u : 0u) | (beta != 0.0f ? 4u : 0u)), M, N, K};
  {
    std::lock_guard<std::mutex> lk(ctx.mu);
    for (auto& pl : ctx.plans) {
      if (pl.key == key) {
        (void)cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                             &d_b_scale, sizeof(d_b_scale));
        (void)cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                             &d_a_scale, sizeof(d_a_scale));
        if (bias_bf16 != nullptr) {
          (void)cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                               &bias_bf16, sizeof(bias_bf16));
        }
        return cublasLtMatmul(ctx.handle, pl.desc, &alpha, b_fp8, pl.la, a_fp8, pl.lb, &beta,
                              c_bf16, pl.lc, c_bf16, pl.lc, &pl.algo, ctx.ws, VisLtCtx::kWs,
                              s) == CUBLAS_STATUS_SUCCESS;
      }
    }
  }

  VisPlan pl{};
  pl.key = key;
  cublasLtMatmulPreference_t pref = nullptr;
  auto destroy_pl = [&]() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (pl.lc) cublasLtMatrixLayoutDestroy(pl.lc);
    if (pl.lb) cublasLtMatrixLayoutDestroy(pl.lb);
    if (pl.la) cublasLtMatrixLayoutDestroy(pl.la);
    if (pl.desc) cublasLtMatmulDescDestroy(pl.desc);
  };
  const cublasOperation_t ta = CUBLAS_OP_T;
  const cublasOperation_t tb = CUBLAS_OP_N;
  const cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
  const cublasLtEpilogue_t epilogue =
      (bias_bf16 != nullptr) ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
  const cudaDataType_t bias_dt = CUDA_R_16BF;

  if (cublasLtMatmulDescCreate(&pl.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode,
                                     sizeof(smode)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode,
                                     sizeof(smode)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_b_scale,
                                     sizeof(d_b_scale)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_a_scale,
                                     sizeof(d_a_scale)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue,
                                     sizeof(epilogue)) != CUBLAS_STATUS_SUCCESS) {
    destroy_pl();
    return false;
  }
  if (bias_bf16 != nullptr) {
    if (cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_bf16,
                                       sizeof(bias_bf16)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dt,
                                       sizeof(bias_dt)) != CUBLAS_STATUS_SUCCESS) {
      destroy_pl();
      return false;
    }
  }
  if (cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_8F_E4M3, K, M, K) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&pl.lc, CUDA_R_16BF, N, M, N) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
    destroy_pl();
    return false;
  }
  const std::size_t ws_lim = VisLtCtx::kWs;
  (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &ws_lim, sizeof(ws_lim));
  cublasLtMatmulHeuristicResult_t heurs[8]{};
  int ret = 0;
  bool ok = false;
  if (cublasLtMatmulAlgoGetHeuristic(ctx.handle, pl.desc, pl.la, pl.lb, pl.lc, pl.lc, pref, 8,
                                     heurs, &ret) == CUBLAS_STATUS_SUCCESS &&
      ret > 0) {
    int best_idx = -1;
    if (ret == 1) {
      best_idx = 0;
    } else {
      // Time candidate FP8 algos using scratch workspace or safe beta=0 probe on c_bf16?
      // Note: c_bf16 may hold live residual when beta != 0, so only time when beta == 0,
      // or probe into ctx.ws when c_bytes <= kWs!
      const std::size_t c_bytes = static_cast<std::size_t>(M) * N * 2u;
      void* probe_c = (beta != 0.0f && c_bytes <= VisLtCtx::kWs) ? ctx.ws : nullptr;
      void* probe_ws = probe_c ? nullptr : ctx.ws;
      const std::size_t probe_ws_sz = probe_c ? 0u : VisLtCtx::kWs;
      if (beta == 0.0f || probe_c != nullptr) {
        void* dst_c = probe_c ? probe_c : c_bf16;
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        float best_ms = 1e30f;
        for (int i = 0; i < ret; ++i) {
          if (cublasLtMatmul(ctx.handle, pl.desc, &alpha, b_fp8, pl.la, a_fp8, pl.lb, &beta, dst_c,
                             pl.lc, dst_c, pl.lc, &heurs[i].algo, probe_ws, probe_ws_sz, s) !=
              CUBLAS_STATUS_SUCCESS) {
            continue;
          }
          cudaEventRecord(e0, s);
          for (int r = 0; r < 3; ++r) {
            (void)cublasLtMatmul(ctx.handle, pl.desc, &alpha, b_fp8, pl.la, a_fp8, pl.lb, &beta,
                                 dst_c, pl.lc, dst_c, pl.lc, &heurs[i].algo, probe_ws, probe_ws_sz,
                                 s);
          }
          cudaEventRecord(e1, s);
          if (cudaEventSynchronize(e1) == cudaSuccess) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ms > 0.0f && ms < best_ms) {
              best_ms = ms;
              best_idx = i;
            }
          }
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
      }
      if (best_idx < 0) best_idx = 0;
    }
    pl.algo = heurs[best_idx].algo;
    ok = (cublasLtMatmul(ctx.handle, pl.desc, &alpha, b_fp8, pl.la, a_fp8, pl.lb, &beta, c_bf16,
                         pl.lc, c_bf16, pl.lc, &pl.algo, ctx.ws, VisLtCtx::kWs, s) ==
          CUBLAS_STATUS_SUCCESS);
  }
  cublasLtMatmulPreferenceDestroy(pref);
  pref = nullptr;
  if (ok) {
    std::lock_guard<std::mutex> lk(ctx.mu);
    if (ctx.plans.size() >= 512) ctx.clear_plans();
    ctx.plans.push_back(pl);
  } else {
    destroy_pl();
  }
  return ok;
}

void launch_vision_layer_norm(const void* src_bf16, void* dst_bf16, const void* w_bf16,
                              const void* b_bf16, std::uint32_t rows, std::uint32_t dim, float eps,
                              void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  vision_layer_norm_to_kernel<<<rows, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(src_bf16), static_cast<__nv_bfloat16*>(dst_bf16),
      static_cast<const __nv_bfloat16*>(w_bf16), static_cast<const __nv_bfloat16*>(b_bf16), rows,
      dim, eps);
}

void launch_vision_layer_norm_fp8(const void* src_bf16, void* dst_fp8, const void* w_bf16,
                                  const void* b_bf16, std::uint32_t rows, std::uint32_t dim,
                                  float eps, void* stream) {
  if (rows == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  vision_layer_norm_fp8_kernel<<<rows, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(src_bf16), static_cast<unsigned char*>(dst_fp8),
      static_cast<const __nv_bfloat16*>(w_bf16), static_cast<const __nv_bfloat16*>(b_bf16), rows,
      dim, eps);
}

void launch_vision_add_inplace(void* dst_bf16, const void* src_bf16, std::uint32_t n_elems,
                               void* stream) {
  if (n_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  vision_add_inplace_kernel<<<(n_elems + 255u) / 256u, 256, 0, s>>>(
      static_cast<__nv_bfloat16*>(dst_bf16), static_cast<const __nv_bfloat16*>(src_bf16), n_elems);
}

void launch_vision_gelu_tanh(void* x_bf16, std::uint32_t n_elems, void* stream) {
  if (n_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  vision_gelu_tanh_kernel<<<(n_elems + 255u) / 256u, 256, 0, s>>>(
      static_cast<__nv_bfloat16*>(x_bf16), n_elems);
}

void launch_vision_gelu_tanh_fp8(const void* x_bf16, void* dst_fp8, std::uint32_t n_elems,
                                 void* stream) {
  if (n_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t n8 = n_elems >> 3;
  vision_gelu_tanh_fp8_kernel<<<(n8 + 255u) / 256u, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<unsigned char*>(dst_fp8), n8);
}

void launch_vision_bf16_to_fp8(const void* src_bf16, void* dst_fp8, std::uint32_t n_elems,
                               void* stream) {
  if (n_elems == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t n8 = n_elems >> 3;
  vision_bf16_to_fp8_kernel<<<(n8 + 255u) / 256u, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(src_bf16), static_cast<unsigned char*>(dst_fp8), n8);
}

void launch_vision_rope_flash_attn_d72(const void* qkv_bf16, void* qr_bf16, void* kr_bf16,
                                       const void* rope_cos_bf16, const void* rope_sin_bf16,
                                       void* out_bf16, std::uint32_t seq, std::uint32_t num_heads,
                                       void* stream) {
  if (seq == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grd_r((seq * VIT_FA_D + 255u) / 256u, num_heads);
  vit_rope_deinterleave_kernel<<<grd_r, 256, 0, s>>>(
      static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<__nv_bfloat16*>(qr_bf16),
      static_cast<__nv_bfloat16*>(kr_bf16), static_cast<const __nv_bfloat16*>(rope_cos_bf16),
      static_cast<const __nv_bfloat16*>(rope_sin_bf16), seq, num_heads, VIT_FA_D);
  dim3 grd_fa((seq + VIT_FA_BM - 1u) / VIT_FA_BM, num_heads);
  vit_flash_attention_d72_kernel<<<grd_fa, 128, 0, s>>>(
      static_cast<const __nv_bfloat16*>(qr_bf16), static_cast<const __nv_bfloat16*>(kr_bf16),
      static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<__nv_bfloat16*>(out_bf16), seq,
      num_heads);
}

void launch_vision_rope_flash_attn_fp8_d72(const void* qkv_bf16, void* qr_fp8, void* kr_fp8,
                                           void* vr_fp8, float* qs_f32, const void* rope_cos_bf16,
                                           const void* rope_sin_bf16, void* out_fp8,
                                           std::uint32_t seq, std::uint32_t num_heads,
                                           void* stream) {
  if (seq == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grd_r((seq + 3u) / 4u, num_heads);
  vit_rope_quant_fp8_kernel<<<grd_r, 128, 0, s>>>(
      static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<unsigned char*>(qr_fp8),
      static_cast<unsigned char*>(kr_fp8), static_cast<unsigned char*>(vr_fp8), qs_f32,
      static_cast<const __nv_bfloat16*>(rope_cos_bf16),
      static_cast<const __nv_bfloat16*>(rope_sin_bf16), seq, num_heads);
  dim3 grd_fa((seq + 127u) / 128u, num_heads);
  vit_flash_attention_fp8_d72_kernel<<<grd_fa, 256, 0, s>>>(
      static_cast<const unsigned char*>(qr_fp8), static_cast<const unsigned char*>(kr_fp8),
      static_cast<const unsigned char*>(vr_fp8), qs_f32, static_cast<unsigned char*>(out_fp8), seq,
      num_heads);
}

void launch_vision_spatial_merge(const void* src_bf16, void* dst_bf16, std::uint32_t grid_h,
                                 std::uint32_t grid_w, std::uint32_t hidden_size,
                                 std::uint32_t merge_size, void* stream) {
  const std::uint32_t out_n = (grid_h / merge_size) * (grid_w / merge_size);
  if (out_n == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t blk = std::min<std::uint32_t>(merge_size * merge_size * hidden_size, 1024u);
  vision_spatial_merge_kernel<<<out_n, blk, 0, s>>>(
      static_cast<const __nv_bfloat16*>(src_bf16), static_cast<__nv_bfloat16*>(dst_bf16), grid_h,
      grid_w, hidden_size, merge_size);
}

}  // namespace glitter::sparkscore
