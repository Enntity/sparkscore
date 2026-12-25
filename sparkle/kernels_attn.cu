// SPDX-License-Identifier: Apache-2.0
#include "kernels_sparkscore.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <mutex>

#include "kernels/pdl_launch.cuh"
#include "kernels/prefill_paged_rows128.cu"

namespace glitter::sparkscore {

namespace {

__constant__ float c_mrope_inv_freq[64];

void ensure_mrope_inv_freq(std::uint32_t rotary_dim, float theta) {
  static std::mutex mu;
  static std::uint32_t cached_dim = 0;
  static float cached_theta = 0.0f;
  std::lock_guard<std::mutex> lk(mu);
  if (cached_dim == rotary_dim && cached_theta == theta) return;
  float h_freq[64]{};
  const std::uint32_t half = std::min<std::uint32_t>(rotary_dim >> 1, 64u);
  for (std::uint32_t i = 0; i < half; ++i) {
    const double exp_d = static_cast<double>(2u * i) / static_cast<double>(rotary_dim);
    h_freq[i] = static_cast<float>(1.0 / std::pow(static_cast<double>(theta), exp_d));
  }
  (void)cudaMemcpyToSymbol(c_mrope_inv_freq, h_freq, sizeof(h_freq));
  cached_dim = rotary_dim;
  cached_theta = theta;
}

// Fused QKV-gate split + offset-from-1 Q/K RMSNorm + interleaved MRoPE + paged KV scatter.
// Supports HD == 256, rotary_dim == 64 (Qwen3.5/3.8 27B), 4 warps (128 threads) per CTA:
// each warp owns 1 head of 1 token (`lane = 0..31` loads/stores 8 BF16s = 1 uint4!).
__global__ void __launch_bounds__(128) fused_attn_qkv_norm_mrope_cache_d256_kernel(
    const __nv_bfloat16* __restrict__ qkv,       // [M, nq*512 + nkv*256 + nkv*256]
    const __nv_bfloat16* __restrict__ q_norm_w,  // [256]
    const __nv_bfloat16* __restrict__ k_norm_w,  // [256]
    const std::uint32_t* __restrict__ pos_t,     // [M]
    const std::uint32_t* __restrict__ pos_h,     // [M]
    const std::uint32_t* __restrict__ pos_w,     // [M]
    const long long* __restrict__ slot_mapping,  // [M]
    __nv_bfloat16* __restrict__ q_out,           // [M, nq * 256]
    __nv_bfloat16* __restrict__ gate_out,        // [M, nq * 256]
    __nv_bfloat16* __restrict__ k_cache,         // [blocks, block_size, nkv, 256]
    __nv_bfloat16* __restrict__ v_cache,         // [blocks, block_size, nkv, 256]
    std::uint32_t num_tokens, std::uint32_t nq, std::uint32_t nkv, std::uint32_t rotary_dim,
    float theta, float eps, std::uint32_t block_size) {
  glitter_pdl_enter();
  const std::uint32_t tok = blockIdx.y;
  if (tok >= num_tokens) return;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t h_idx = blockIdx.x * 4u + warp;
  if (h_idx >= nq + nkv) return;

  constexpr std::uint32_t HD = 256u;
  const std::uint32_t qg_elems = nq * 2u * HD;
  const std::uint32_t kv_elems = nkv * HD;
  const std::uint32_t total_stride = qg_elems + 2u * kv_elems;
  const __nv_bfloat16* row = qkv + static_cast<std::size_t>(tok) * total_stride;

  __shared__ float sm[4][256];

  const bool is_q = (h_idx < nq);
  const __nv_bfloat16* src_x = nullptr;
  const __nv_bfloat16* norm_w = nullptr;
  __nv_bfloat16* dst_x = nullptr;

  if (is_q) {
    src_x = row + static_cast<std::size_t>(h_idx) * (2u * HD);
    // Copy gate_h [256] via 1 coalesced uint4 per lane!
    const __nv_bfloat16* src_gate = src_x + HD;
    __nv_bfloat16* dst_gate = gate_out + (static_cast<std::size_t>(tok) * nq + h_idx) * HD;
    reinterpret_cast<uint4*>(dst_gate)[lane] = reinterpret_cast<const uint4*>(src_gate)[lane];
    norm_w = q_norm_w;
    dst_x = q_out + (static_cast<std::size_t>(tok) * nq + h_idx) * HD;
  } else {
    const std::uint32_t kvh = h_idx - nq;
    const long long slot = slot_mapping[tok];
    if (slot < 0) return;
    const std::size_t blk = static_cast<std::size_t>(slot) / block_size;
    const std::size_t boff = static_cast<std::size_t>(slot) % block_size;
    const std::size_t cache_off =
        (blk * block_size + boff) * kv_elems + static_cast<std::size_t>(kvh) * HD;

    // Copy V directly to v_cache via 1 coalesced uint4 per lane!
    const __nv_bfloat16* src_v = row + qg_elems + kv_elems + static_cast<std::size_t>(kvh) * HD;
    reinterpret_cast<uint4*>(v_cache + cache_off)[lane] =
        reinterpret_cast<const uint4*>(src_v)[lane];

    src_x = row + qg_elems + static_cast<std::size_t>(kvh) * HD;
    norm_w = k_norm_w;
    dst_x = k_cache + cache_off;
  }

  // Load 8 BF16s of Q or K + 8 BF16s of norm_w, compute sum-of-squares in FP32
  const uint4 xv = reinterpret_cast<const uint4*>(src_x)[lane];
  const uint4 wv = reinterpret_cast<const uint4*>(norm_w)[lane];
  const unsigned int xw[4] = {xv.x, xv.y, xv.z, xv.w};
  const unsigned int ww[4] = {wv.x, wv.y, wv.z, wv.w};
  float xf[8], wf[8];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw[i]));
    const float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww[i]));
    xf[2 * i] = fx.x;
    xf[2 * i + 1] = fx.y;
    wf[2 * i] = fw.x;
    wf[2 * i + 1] = fw.y;
    sq += fx.x * fx.x + fx.y * fx.y;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off);
  }
  const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);

  // Apply offset-from-1 RMSNorm; round to BF16 -> float to match exact 2-step Q/K norm + RoPE bits
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float normed = __bfloat162float(__float2bfloat16(xf[i] * inv_rms * (1.0f + wf[i])));
    sm[warp][lane * 8u + i] = normed;
  }
  __syncwarp();

  // Apply partial interleaved MRoPE on [0..rotary_dim): lane owns pair (lane, lane + half_rot)
  const std::uint32_t half_rot = rotary_dim >> 1;
  if (lane < half_rot) {
    const std::uint32_t section = lane % 3u;
    const std::uint32_t abs_pos =
        (section == 0u) ? pos_t[tok] : ((section == 1u) ? pos_h[tok] : pos_w[tok]);
    const float angle = static_cast<float>(abs_pos) * c_mrope_inv_freq[lane];
    float s, c;
    sincosf(angle, &s, &c);
    const float x0 = sm[warp][lane];
    const float x1 = sm[warp][lane + half_rot];
    sm[warp][lane] = x0 * c - x1 * s;
    sm[warp][lane + half_rot] = x1 * c + x0 * s;
  }
  __syncwarp();

  // Pack 8 BF16s and write coalesced uint4 to q_out or k_cache[slot]
  unsigned int ow[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 p =
        __floats2bfloat162_rn(sm[warp][lane * 8u + 2 * i], sm[warp][lane * 8u + 2 * i + 1]);
    ow[i] = *reinterpret_cast<const unsigned int*>(&p);
  }
  reinterpret_cast<uint4*>(dst_x)[lane] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

// Per-token dynamic FP8 E4M3 variant: writes E4M3 + per-(token, head) FP32 scale to paged cache.
__global__ void __launch_bounds__(128) fused_attn_qkv_norm_mrope_cache_d256_fp8_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const std::uint32_t* __restrict__ pos_t,
    const std::uint32_t* __restrict__ pos_h,
    const std::uint32_t* __restrict__ pos_w,
    const long long* __restrict__ slot_mapping,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    unsigned char* __restrict__ k_cache_fp8,
    unsigned char* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_cache,
    float* __restrict__ v_scale_cache,
    std::uint32_t num_tokens, std::uint32_t nq, std::uint32_t nkv, std::uint32_t rotary_dim,
    float eps, std::uint32_t block_size) {
  glitter_pdl_enter();
  const std::uint32_t tok = blockIdx.y;
  if (tok >= num_tokens) return;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t h_idx = blockIdx.x * 4u + warp;
  if (h_idx >= nq + nkv) return;

  constexpr std::uint32_t HD = 256u;
  const std::uint32_t qg_elems = nq * 2u * HD;
  const std::uint32_t kv_elems = nkv * HD;
  const std::uint32_t total_stride = qg_elems + 2u * kv_elems;
  const __nv_bfloat16* row = qkv + static_cast<std::size_t>(tok) * total_stride;

  __shared__ float sm[4][256];

  const bool is_q = (h_idx < nq);
  const __nv_bfloat16* src_x = nullptr;
  const __nv_bfloat16* norm_w = nullptr;
  std::size_t cache_off = 0;
  std::size_t scale_off = 0;

  if (is_q) {
    src_x = row + static_cast<std::size_t>(h_idx) * (2u * HD);
    const __nv_bfloat16* src_gate = src_x + HD;
    __nv_bfloat16* dst_gate = gate_out + (static_cast<std::size_t>(tok) * nq + h_idx) * HD;
    reinterpret_cast<uint4*>(dst_gate)[lane] = reinterpret_cast<const uint4*>(src_gate)[lane];
    norm_w = q_norm_w;
  } else {
    const std::uint32_t kvh = h_idx - nq;
    const long long slot = slot_mapping[tok];
    if (slot < 0) return;
    const std::size_t blk = static_cast<std::size_t>(slot) / block_size;
    const std::size_t boff = static_cast<std::size_t>(slot) % block_size;
    scale_off = (blk * block_size + boff) * nkv + static_cast<std::size_t>(kvh);
    cache_off = scale_off * HD;

    // Quantize V with per-(token, head) dynamic E4M3 scale (zero clipping, zero subnormals!)
    const __nv_bfloat16* src_v = row + qg_elems + kv_elems + static_cast<std::size_t>(kvh) * HD;
    const uint4 vv = reinterpret_cast<const uint4*>(src_v)[lane];
    const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
    const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
    const float2 vf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.z));
    const float2 vf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.w));
    float amax_v = fmaxf(
        fmaxf(fmaxf(fabsf(vf0.x), fabsf(vf0.y)), fmaxf(fabsf(vf1.x), fabsf(vf1.y))),
        fmaxf(fmaxf(fabsf(vf2.x), fabsf(vf2.y)), fmaxf(fabsf(vf3.x), fabsf(vf3.y))));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax_v = fmaxf(amax_v, __shfl_xor_sync(0xffffffffu, amax_v, off));
    }
    const float v_sc = (amax_v > 0.0f) ? (amax_v * (1.0f / 448.0f)) : 1.0f;
    const float inv_v = (amax_v > 0.0f) ? (448.0f / amax_v) : 0.0f;
    if (lane == 0u) v_scale_cache[scale_off] = v_sc;
    unsigned short p0, p1, p2, p3;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p0) : "f"(vf0.y * inv_v), "f"(vf0.x * inv_v));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p1) : "f"(vf1.y * inv_v), "f"(vf1.x * inv_v));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p2) : "f"(vf2.y * inv_v), "f"(vf2.x * inv_v));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p3) : "f"(vf3.y * inv_v), "f"(vf3.x * inv_v));
    reinterpret_cast<uint2*>(v_cache_fp8 + cache_off)[lane] = make_uint2(
        static_cast<unsigned int>(p0) | (static_cast<unsigned int>(p1) << 16),
        static_cast<unsigned int>(p2) | (static_cast<unsigned int>(p3) << 16));

    src_x = row + qg_elems + static_cast<std::size_t>(kvh) * HD;
    norm_w = k_norm_w;
  }

  const uint4 xv = reinterpret_cast<const uint4*>(src_x)[lane];
  const uint4 wv = reinterpret_cast<const uint4*>(norm_w)[lane];
  const unsigned int xw[4] = {xv.x, xv.y, xv.z, xv.w};
  const unsigned int ww[4] = {wv.x, wv.y, wv.z, wv.w};
  float xf[8], wf[8];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw[i]));
    const float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww[i]));
    xf[2 * i] = fx.x;
    xf[2 * i + 1] = fx.y;
    wf[2 * i] = fw.x;
    wf[2 * i + 1] = fw.y;
    sq += fx.x * fx.x + fx.y * fx.y;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
  const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    sm[warp][lane * 8u + i] = __bfloat162float(__float2bfloat16(xf[i] * inv_rms * (1.0f + wf[i])));
  }
  __syncwarp();

  const std::uint32_t half_rot = rotary_dim >> 1;
  if (lane < half_rot) {
    const std::uint32_t section = lane % 3u;
    const std::uint32_t abs_pos =
        (section == 0u) ? pos_t[tok] : ((section == 1u) ? pos_h[tok] : pos_w[tok]);
    const float angle = static_cast<float>(abs_pos) * c_mrope_inv_freq[lane];
    float s, c;
    sincosf(angle, &s, &c);
    const float x0 = sm[warp][lane];
    const float x1 = sm[warp][lane + half_rot];
    sm[warp][lane] = x0 * c - x1 * s;
    sm[warp][lane + half_rot] = x1 * c + x0 * s;
  }
  __syncwarp();

  if (is_q) {
    __nv_bfloat16* dst_q = q_out + (static_cast<std::size_t>(tok) * nq + h_idx) * HD;
    unsigned int ow[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __nv_bfloat162 p =
          __floats2bfloat162_rn(sm[warp][lane * 8u + 2 * i], sm[warp][lane * 8u + 2 * i + 1]);
      ow[i] = *reinterpret_cast<const unsigned int*>(&p);
    }
    reinterpret_cast<uint4*>(dst_q)[lane] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
  } else {
    float kf[8];
    float amax_k = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      kf[i] = sm[warp][lane * 8u + i];
      amax_k = fmaxf(amax_k, fabsf(kf[i]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, off));
    }
    const float k_sc = (amax_k > 0.0f) ? (amax_k * (1.0f / 448.0f)) : 1.0f;
    const float inv_k = (amax_k > 0.0f) ? (448.0f / amax_k) : 0.0f;
    if (lane == 0u) k_scale_cache[scale_off] = k_sc;
    unsigned short p0, p1, p2, p3;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                 : "=h"(p0) : "f"(kf[1] * inv_k), "f"(kf[0] * inv_k));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                 : "=h"(p1) : "f"(kf[3] * inv_k), "f"(kf[2] * inv_k));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                 : "=h"(p2) : "f"(kf[5] * inv_k), "f"(kf[4] * inv_k));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                 : "=h"(p3) : "f"(kf[7] * inv_k), "f"(kf[6] * inv_k));
    reinterpret_cast<uint2*>(k_cache_fp8 + cache_off)[lane] = make_uint2(
        static_cast<unsigned int>(p0) | (static_cast<unsigned int>(p1) << 16),
        static_cast<unsigned int>(p2) | (static_cast<unsigned int>(p3) << 16));
  }
}

__global__ void __launch_bounds__(128) copy_kv_partial_blocks_fp8_kernel(
    unsigned char* __restrict__ k_cache, unsigned char* __restrict__ v_cache,
    float* __restrict__ k_scale, float* __restrict__ v_scale,
    const int* __restrict__ src_blocks, const int* __restrict__ dst_blocks,
    const int* __restrict__ row_counts, std::uint32_t num_copies, std::uint32_t nkv,
    std::uint32_t kv_elems, std::uint32_t block_size) {
  glitter_pdl_enter();
  const std::uint32_t ci = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  if (ci >= num_copies) return;
  if (static_cast<int>(r) >= row_counts[ci]) return;
  const int sb = src_blocks[ci];
  const int db = dst_blocks[ci];
  if (sb < 0 || db < 0 || sb == db) return;

  const std::size_t off_s = (static_cast<std::size_t>(sb) * block_size + r) * kv_elems;
  const std::size_t off_d = (static_cast<std::size_t>(db) * block_size + r) * kv_elems;
  const std::uint32_t nvec = kv_elems / 16u;
  auto* kd = reinterpret_cast<uint4*>(k_cache + off_d);
  const auto* ks = reinterpret_cast<const uint4*>(k_cache + off_s);
  auto* vd = reinterpret_cast<uint4*>(v_cache + off_d);
  const auto* vs = reinterpret_cast<const uint4*>(v_cache + off_s);
  for (std::uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
    kd[i] = ks[i];
    vd[i] = vs[i];
  }
  if (threadIdx.x < nkv) {
    const std::size_t sc_s = (static_cast<std::size_t>(sb) * block_size + r) * nkv + threadIdx.x;
    const std::size_t sc_d = (static_cast<std::size_t>(db) * block_size + r) * nkv + threadIdx.x;
    k_scale[sc_d] = k_scale[sc_s];
    v_scale[sc_d] = v_scale[sc_s];
  }
}

// Batched partial KV block copy: copies `row_counts[i]` leading tokens of `src_blocks[i]`
// into `dst_blocks[i]` for both k_cache and v_cache. Grid: (num_copies, max_rows=16).
__global__ void __launch_bounds__(128) copy_kv_partial_blocks_kernel(
    __nv_bfloat16* __restrict__ k_cache, __nv_bfloat16* __restrict__ v_cache,
    const int* __restrict__ src_blocks, const int* __restrict__ dst_blocks,
    const int* __restrict__ row_counts, std::uint32_t num_copies, std::uint32_t kv_elems,
    std::uint32_t block_size) {
  glitter_pdl_enter();
  const std::uint32_t ci = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  if (ci >= num_copies) return;
  if (static_cast<int>(r) >= row_counts[ci]) return;
  const int sb = src_blocks[ci];
  const int db = dst_blocks[ci];
  if (sb < 0 || db < 0 || sb == db) return;

  const std::size_t off_s = (static_cast<std::size_t>(sb) * block_size + r) * kv_elems;
  const std::size_t off_d = (static_cast<std::size_t>(db) * block_size + r) * kv_elems;
  const std::uint32_t nvec = kv_elems / 8u;
  auto* kd = reinterpret_cast<uint4*>(k_cache + off_d);
  const auto* ks = reinterpret_cast<const uint4*>(k_cache + off_s);
  auto* vd = reinterpret_cast<uint4*>(v_cache + off_d);
  const auto* vs = reinterpret_cast<const uint4*>(v_cache + off_s);
  for (std::uint32_t i = threadIdx.x; i < nvec; i += blockDim.x) {
    kd[i] = ks[i];
    vd[i] = vs[i];
  }
}

// Cached TMA CUtensorMap descriptors keyed by (k_cache, v_cache, total_kv_blocks, nkv, hd).
struct TmaCache {
  std::mutex mu;
  const void* k_ptr{nullptr};
  const void* v_ptr{nullptr};
  std::uint32_t blocks{0};
  std::uint32_t nkv{0};
  std::uint32_t hd{0};
  bool valid{false};
  CUtensorMap kmap{};
  CUtensorMap vmap{};

  bool get(const void* k, const void* v, std::uint32_t num_blocks, std::uint32_t nkv_in,
           std::uint32_t hd_in, CUtensorMap& out_k, CUtensorMap& out_v) {
    std::lock_guard<std::mutex> lk(mu);
    if (valid && k == k_ptr && v == v_ptr && num_blocks == blocks && nkv_in == nkv &&
        hd_in == hd) {
      out_k = kmap;
      out_v = vmap;
      return true;
    }
    valid = false;
    if (!k || !v || num_blocks == 0 || hd_in != 256u) return false;
    const cuuint64_t cols = static_cast<cuuint64_t>(nkv_in) * hd_in;
    const cuuint64_t rows = static_cast<cuuint64_t>(num_blocks) * 16ull;
    const cuuint64_t global_dim[2] = {cols, rows};
    const cuuint64_t global_strides[1] = {cols * 2ull};
    const cuuint32_t box_dim[2] = {64u, 16u};
    const cuuint32_t elem_strides[2] = {1u, 1u};
    CUresult r1 = cuTensorMapEncodeTiled(
        &kmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2u, const_cast<void*>(k), global_dim,
        global_strides, box_dim, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    CUresult r2 = cuTensorMapEncodeTiled(
        &vmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2u, const_cast<void*>(v), global_dim,
        global_strides, box_dim, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r1 != CUDA_SUCCESS || r2 != CUDA_SUCCESS) {
      return false;
    }
    k_ptr = k;
    v_ptr = v;
    blocks = num_blocks;
    nkv = nkv_in;
    hd = hd_in;
    valid = true;
    out_k = kmap;
    out_v = vmap;
    return true;
  }
};

TmaCache& tma_cache() {
  static TmaCache c;
  return c;
}

}  // namespace

void launch_fused_attn_qkv_norm_mrope_cache(
    const void* qkv_bf16, const void* q_norm_w, const void* k_norm_w,
    const std::uint32_t* pos_t, const std::uint32_t* pos_h, const std::uint32_t* pos_w,
    const std::int64_t* slot_mapping, void* q_out, void* gate_out, void* k_cache, void* v_cache,
    std::uint32_t num_tokens, std::uint32_t nq, std::uint32_t nkv, std::uint32_t hd,
    std::uint32_t rotary_dim, float theta, float eps, std::uint32_t block_size, void* stream) {
  if (num_tokens == 0) return;
  ensure_mrope_inv_freq(rotary_dim, theta);
  auto s = static_cast<cudaStream_t>(stream);
  (void)hd;  // Specialized for Qwen3.5/3.8 HD == 256
  dim3 grid((nq + nkv + 3u) / 4u, num_tokens, 1u);
  pdl_launch(fused_attn_qkv_norm_mrope_cache_d256_kernel, grid, dim3(128), 0, s,
             static_cast<const __nv_bfloat16*>(qkv_bf16),
             static_cast<const __nv_bfloat16*>(q_norm_w),
             static_cast<const __nv_bfloat16*>(k_norm_w), pos_t, pos_h, pos_w,
             reinterpret_cast<const long long*>(slot_mapping), static_cast<__nv_bfloat16*>(q_out),
             static_cast<__nv_bfloat16*>(gate_out), static_cast<__nv_bfloat16*>(k_cache),
             static_cast<__nv_bfloat16*>(v_cache), num_tokens, nq, nkv, rotary_dim, theta, eps,
             block_size);
}

void launch_fused_attn_qkv_norm_mrope_cache_fp8(
    const void* qkv_bf16, const void* q_norm_w, const void* k_norm_w,
    const std::uint32_t* pos_t, const std::uint32_t* pos_h, const std::uint32_t* pos_w,
    const std::int64_t* slot_mapping, void* q_out, void* gate_out, void* k_cache_fp8,
    void* v_cache_fp8, float* k_scale_cache, float* v_scale_cache, std::uint32_t num_tokens,
    std::uint32_t nq, std::uint32_t nkv, std::uint32_t hd, std::uint32_t rotary_dim, float theta,
    float eps, std::uint32_t block_size, void* stream) {
  if (num_tokens == 0) return;
  ensure_mrope_inv_freq(rotary_dim, theta);
  auto s = static_cast<cudaStream_t>(stream);
  (void)hd;
  dim3 grid((nq + nkv + 3u) / 4u, num_tokens, 1u);
  pdl_launch(fused_attn_qkv_norm_mrope_cache_d256_fp8_kernel, grid, dim3(128), 0, s,
             static_cast<const __nv_bfloat16*>(qkv_bf16),
             static_cast<const __nv_bfloat16*>(q_norm_w),
             static_cast<const __nv_bfloat16*>(k_norm_w), pos_t, pos_h, pos_w,
             reinterpret_cast<const long long*>(slot_mapping), static_cast<__nv_bfloat16*>(q_out),
             static_cast<__nv_bfloat16*>(gate_out), static_cast<unsigned char*>(k_cache_fp8),
             static_cast<unsigned char*>(v_cache_fp8), k_scale_cache, v_scale_cache, num_tokens, nq,
             nkv, rotary_dim, eps, block_size);
}

void launch_copy_kv_partial_blocks_fp8(void* k_cache_fp8, void* v_cache_fp8, float* k_scale_cache,
                                       float* v_scale_cache, const int* src_blocks,
                                       const int* dst_blocks, const int* row_counts,
                                       std::uint32_t num_copies, std::uint32_t nkv,
                                       std::uint32_t hd, std::uint32_t block_size, void* stream) {
  if (num_copies == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid(num_copies, block_size, 1u);
  pdl_launch(copy_kv_partial_blocks_fp8_kernel, grid, dim3(128), 0, s,
             static_cast<unsigned char*>(k_cache_fp8), static_cast<unsigned char*>(v_cache_fp8),
             k_scale_cache, v_scale_cache, src_blocks, dst_blocks, row_counts, num_copies, nkv,
             nkv * hd, block_size);
}

void launch_copy_kv_partial_blocks(void* k_cache, void* v_cache, const int* src_blocks,
                                   const int* dst_blocks, const int* row_counts,
                                   std::uint32_t num_copies, std::uint32_t nkv, std::uint32_t hd,
                                   std::uint32_t block_size, void* stream) {
  if (num_copies == 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid(num_copies, block_size, 1u);
  pdl_launch(copy_kv_partial_blocks_kernel, grid, dim3(128), 0, s,
             static_cast<__nv_bfloat16*>(k_cache), static_cast<__nv_bfloat16*>(v_cache), src_blocks,
             dst_blocks, row_counts, num_copies, nkv * hd, block_size);
}

void launch_prefill_paged_rows128_gqa(const void* q_bf16, const void* k_cache, const void* v_cache,
                                      std::uint32_t total_kv_blocks, void* out_bf16,
                                      const int* const* block_table_ptrs, std::uint32_t batch_size,
                                      const int* cu_seqlens, const int* kv_lens,
                                      const int* state_end, const int* pack_streams,
                                      std::uint32_t max_q_len, std::uint32_t nq, std::uint32_t nkv,
                                      std::uint32_t hd, std::uint32_t block_size, float inv_sqrt_d,
                                      void* stream) {
  if (batch_size == 0 || max_q_len == 0) return;
  constexpr std::uint32_t kAttnSmemPad = 4u * rows128::TILE_PAD;
  constexpr std::uint32_t kAttnSmemTma = 4u * rows128::TILE_TMA;
  static std::once_flag once;
  std::call_once(once, []() {
    cudaFuncSetAttribute(prefill_paged_bf16_rows128_gqa,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kAttnSmemPad));
    cudaFuncSetAttribute(prefill_paged_bf16_rows128_gqa_tma,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kAttnSmemTma));
  });
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t g = nq / nkv;
  const std::uint32_t flat_rows = max_q_len * g;
  dim3 grid(nkv, (flat_rows + 127u) / 128u, batch_size);

  CUtensorMap kmap{}, vmap{};
  if (block_size == 16u &&
      tma_cache().get(k_cache, v_cache, total_kv_blocks, nkv, hd, kmap, vmap)) {
    pdl_launch(prefill_paged_bf16_rows128_gqa_tma, grid, dim3(256), kAttnSmemTma, s,
               static_cast<const __nv_bfloat16*>(q_bf16),
               static_cast<const __nv_bfloat16*>(k_cache),
               static_cast<const __nv_bfloat16*>(v_cache), static_cast<__nv_bfloat16*>(out_bf16),
               block_table_ptrs, batch_size, cu_seqlens, kv_lens, state_end, pack_streams,
               max_q_len, 0u, 0u, nq, nkv, hd, block_size, 0u, 1u, inv_sqrt_d, kmap, vmap);
    return;
  }

  pdl_launch(prefill_paged_bf16_rows128_gqa, grid, dim3(256), kAttnSmemPad, s,
             static_cast<const __nv_bfloat16*>(q_bf16), static_cast<const __nv_bfloat16*>(k_cache),
             static_cast<const __nv_bfloat16*>(v_cache), static_cast<__nv_bfloat16*>(out_bf16),
             block_table_ptrs, batch_size, cu_seqlens, kv_lens, state_end, pack_streams, max_q_len,
             0u, 0u, nq, nkv, hd, block_size, 0u, 1u, inv_sqrt_d);
}

}  // namespace glitter::sparkscore

namespace glitter::sparkscore {
// Each stream is fully bidirectional within its own logical KV extent.
// Use that extent as state_end to disable the causal tile bound as well.
__global__ void __launch_bounds__(256) nemotron_attention_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* out,
    const int* cu, const int* lens, const int* tiles, int streams, int rows) {
  rows128_body<false, true, 1, 128>(q, k, v, out, nullptr, streams, cu, lens, lens, nullptr,
      rows, 0, 0, 32, 8, 128, 0, 0, 0, 0.08838834765f, nullptr, nullptr, tiles);
}

void nemotron_attention(const void* q, const void* k, const void* v, void* out, const int* cu,
                        const int* lens, const int* tiles, int streams, int rows, int count, void* stream) {
  nemotron_attention_kernel<<<dim3(8, count), 256, 4 * 32 * 136 * 2, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
      static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out), cu, lens, tiles, streams, rows);
}
}  // namespace glitter::sparkscore
