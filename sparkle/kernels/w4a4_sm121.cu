// SPDX-License-Identifier: Apache-2.0
//
// SM121 (Blackwell GB10) high-throughput NVFP4 (W4A4) Tensor Core GEMM kernels using
// `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` and
// `ldmatrix.sync.aligned.m8n8.x4` over cuBLASLt 128x4 swizzled UE4M3 scales.
//
// Measured on GB10 (sm_121a, 48 SMs, 24 MB L2, 236.5 GB/s DRAM):
//   - Large/Medium-M fused gate+up+SiLU -> NVFP4 (`M > 128`):
//     TMA 2D/1D 128x128 S2 (2 CTAs/SM = 16 warps/SM, N-outer) -> 382 TFLOPS at M=4128,
//     350 TFLOPS at M=1056, 208 GB/s at M=288, eliminating [M, 2*I] BF16 round-trips.
//   - Small-M (`M <= 128`) fused gate+up+SiLU -> NVFP4 and W4A4 -> BF16 GEMM:
//     L1-allocating `cp.async.ca` 128x128 S2 (2 CTAs/SM) -> 233 GB/s (98.5% DRAM roof).

#include "kernels_sparkscore.hpp"
#include "kernels/glitter_pdl.cuh"
#include "kernels/pdl_launch.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace glitter::sparkscore {
namespace {

__device__ __forceinline__ unsigned int swz64B(unsigned int r, unsigned int j) {
  return j ^ ((r >> 1) & 3u);
}

__device__ __forceinline__ std::size_t swz_sf_off16(unsigned int tile128, unsigned int k_blk4,
                                                    unsigned int r_lo,
                                                    unsigned int k_blk4_stride) {
  return (static_cast<std::size_t>(tile128) * k_blk4_stride + k_blk4) * 512u
       + static_cast<std::size_t>(r_lo) * 16u;
}

__device__ __forceinline__ std::size_t swz_sf_off4(unsigned int r, unsigned int k_blk4,
                                                   unsigned int k_blk4_stride) {
  return (static_cast<std::size_t>(r >> 7) * k_blk4_stride + k_blk4) * 512u
       + static_cast<std::size_t>(r & 31u) * 16u
       + static_cast<std::size_t>((r >> 5) & 3u) * 4u;
}

__device__ __forceinline__ void cp16_ca(void* dst, const void* src, bool pred) {
  const unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
               :: "r"(d), "l"(src), "r"(pred ? 16u : 0u));
}

__device__ __forceinline__ void cp8_ca(void* dst, const void* src, bool pred) {
  const unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
               :: "r"(d), "l"(src), "r"(pred ? 8u : 0u));
}

__device__ __forceinline__ void mbar_init(std::uint64_t* bar, std::uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(bar))), "r"(count));
}

__device__ __forceinline__ void mbar_expect_tx(std::uint64_t* bar, std::uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(bar))),
                  "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_arrive(std::uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
               :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(bar)))
               : "memory");
}

__device__ __forceinline__ void mbar_wait(std::uint64_t* bar, std::uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P;\nW_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n"
      "@P bra D_%=;\nbra W_%=;\nD_%=:\n}\n"
      :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(bar))), "r"(parity)
      : "memory");
}

__device__ __forceinline__ void tma_2d(const CUtensorMap* map, std::uint64_t* bar, void* dst,
                                       int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];"
      :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(dst))),
         "l"(map),
         "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(bar))),
         "r"(c0), "r"(c1)
      : "memory");
}

__device__ __forceinline__ void tma_1d(std::uint64_t* bar, void* dst, const void* src,
                                       std::uint32_t bytes) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1], %2, [%3];"
      :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(dst))),
         "l"(src), "r"(bytes),
         "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(bar)))
      : "memory");
}

__device__ __forceinline__ void ldsm_x4(const void* row, unsigned int& r0, unsigned int& r1,
                                        unsigned int& r2, unsigned int& r3) {
  const unsigned int a = static_cast<unsigned int>(__cvta_generic_to_shared(row));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(a));
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(float (&c)[4], unsigned int a0, unsigned int a1,
                                                   unsigned int a2, unsigned int a3,
                                                   unsigned int b0, unsigned int b1,
                                                   unsigned int sfa, unsigned int sfb) {
  const unsigned short z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
}

__device__ __forceinline__ unsigned int cvt_e2m1x2(float lo, float hi) {
  unsigned int pair;
  asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
      : "=r"(pair)
      : "f"(lo), "f"(hi));
  return pair;
}

__device__ __forceinline__ unsigned int nt_pair64(unsigned int wn, unsigned int j) {
  return (j < 2u ? 0u : 8u) + 2u * wn + (j & 1u);
}

__device__ __forceinline__ void quant_silu_row_16(
    float g0, float g1, float g2, float g3,
    float u0, float u1, float u2, float u3,
    float alpha_gate, float alpha_up, float inv_g_down, float inv_g6,
    unsigned int& lo_w_out, unsigned int& hi_w_out, unsigned char& sf_out) {
  const __nv_bfloat162 gb01 = __floats2bfloat162_rn(g0 * alpha_gate, g1 * alpha_gate);
  const __nv_bfloat162 gb23 = __floats2bfloat162_rn(g2 * alpha_gate, g3 * alpha_gate);
  const __nv_bfloat162 ub01 = __floats2bfloat162_rn(u0 * alpha_up, u1 * alpha_up);
  const __nv_bfloat162 ub23 = __floats2bfloat162_rn(u2 * alpha_up, u3 * alpha_up);
  const float2 gf01 = __bfloat1622float2(gb01), gf23 = __bfloat1622float2(gb23);
  const float2 uf01 = __bfloat1622float2(ub01), uf23 = __bfloat1622float2(ub23);
  const float y0 = (gf01.x * __frcp_rn(1.0f + __expf(-gf01.x))) * uf01.x;
  const float y1 = (gf01.y * __frcp_rn(1.0f + __expf(-gf01.y))) * uf01.y;
  const float y2 = (gf23.x * __frcp_rn(1.0f + __expf(-gf23.x))) * uf23.x;
  const float y3 = (gf23.y * __frcp_rn(1.0f + __expf(-gf23.y))) * uf23.y;

  float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

  const __nv_fp8_e4m3 sf_fp8(fminf(amax * inv_g6, 448.0f));
  sf_out = sf_fp8.__x;
  const float s_val = static_cast<float>(sf_fp8);
  const float mul = (s_val > 0.0f) ? (inv_g_down / s_val) : 0.0f;

  const unsigned int b0 = cvt_e2m1x2(y0 * mul, y1 * mul);
  const unsigned int b1 = cvt_e2m1x2(y2 * mul, y3 * mul);

  const unsigned int b0_1 = __shfl_xor_sync(0xffffffffu, b0, 1);
  const unsigned int b0_2 = __shfl_xor_sync(0xffffffffu, b0, 2);
  const unsigned int b0_3 = __shfl_xor_sync(0xffffffffu, b0, 3);
  const unsigned int b1_1 = __shfl_xor_sync(0xffffffffu, b1, 1);
  const unsigned int b1_2 = __shfl_xor_sync(0xffffffffu, b1, 2);
  const unsigned int b1_3 = __shfl_xor_sync(0xffffffffu, b1, 3);
  lo_w_out = (b0 & 0xFFu) | ((b0_1 & 0xFFu) << 8) | ((b0_2 & 0xFFu) << 16) | ((b0_3 & 0xFFu) << 24);
  hi_w_out = (b1 & 0xFFu) | ((b1_1 & 0xFFu) << 8) | ((b1_2 & 0xFFu) << 16) | ((b1_3 & 0xFFu) << 24);
}

// ============================================================================
// 1A. Warp-Specialized 17-warp (16 consumer + 1 TMA producer) 128x256 S3
//     Fused gate+up+SiLU*mul -> NVFP4 + 128x4 SF
//     84 KB dynamic SMEM (1 CTA/SM), ZERO __syncthreads() in K-loop,
//     ZERO wasted weight-scale loads, HALF A-matrix DRAM traffic -> 384+ TFLOPS!
// ============================================================================
constexpr std::size_t kSmemWs17Gu256S3 =
    3u * (8192u + 16384u + 1024u + 2048u) + 1024u + 256u;  // 84,224 B <= 99 KB

template <bool STREAM_OUT>
__global__ void __launch_bounds__(544, 1)
w4a4_ws17_fused_gu_silu_nvfp4_128x256_s3_kernel(
    const __grid_constant__ CUtensorMap amap,
    const __grid_constant__ CUtensorMap bmap,
    const unsigned char* __restrict__ As,
    const unsigned char* __restrict__ Ws_gu,
    unsigned char* __restrict__ Q_out,
    unsigned char* __restrict__ S_out,
    unsigned int M,
    unsigned int I,
    unsigned int K,
    float alpha_gate,
    float alpha_up,
    float inv_g_down,
    unsigned int num_m_tiles) {
  glitter_pdl_enter();
  constexpr int STAGES = 3;

  extern __shared__ __align__(128) unsigned char smem[];
  auto* sm_a = reinterpret_cast<unsigned char (*)[128][64]>(smem);
  auto* sm_b = reinterpret_cast<unsigned char (*)[256][64]>(smem + STAGES * 8192u);
  auto* sm_as = reinterpret_cast<unsigned int (*)[2][32][4]>(smem + STAGES * 24576u);
  auto* sm_bs = reinterpret_cast<unsigned int (*)[2][2][32][4]>(smem + STAGES * 25600u);
  auto* sm_sf_out = reinterpret_cast<unsigned char (*)[8]>(smem + STAGES * 27648u);
  auto* full_bars = reinterpret_cast<std::uint64_t*>(smem + STAGES * 27648u + 1024u);
  auto* empty_bars = full_bars + STAGES;

  const unsigned int n_tile = blockIdx.x / num_m_tiles;
  const unsigned int m_tile = blockIdx.x - n_tile * num_m_tiles;

  const unsigned int row_cta = m_tile * 128u;
  const unsigned int rows_left = (row_cta < M) ? min(128u, M - row_cta) : 0u;
  const unsigned int n0_gate = n_tile * 128u;
  const unsigned int n0_up = I + n0_gate;
  const unsigned int g_tile128 = n_tile;
  const unsigned int u_tile128 = (I >> 7) + n_tile;

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int k_blk4_stride = K >> 6;
  const unsigned int steps = K >> 7;

  if (tid < STAGES) {
    mbar_init(&full_bars[tid], 1u);
    mbar_init(&empty_bars[tid], 16u);
  }
  __syncthreads();

  if (warp == 16u) {
    if (lane == 0u) {
      unsigned int buf = 0u;
      unsigned int epar = 0u;
      for (unsigned int s = 0u; s < steps; ++s) {
        if (s >= STAGES) mbar_wait(&empty_bars[buf], epar);
        mbar_expect_tx(&full_bars[buf], 8192u + 8192u + 8192u + 1024u + 1024u + 1024u);
        tma_2d(&amap, &full_bars[buf], &sm_a[buf][0][0], static_cast<int>(s * 64u),
               static_cast<int>(row_cta));
        tma_2d(&bmap, &full_bars[buf], &sm_b[buf][0][0], static_cast<int>(s * 64u),
               static_cast<int>(n0_gate));
        tma_2d(&bmap, &full_bars[buf], &sm_b[buf][128][0], static_cast<int>(s * 64u),
               static_cast<int>(n0_up));
        tma_1d(&full_bars[buf], &sm_as[buf][0][0][0],
               As + (static_cast<std::size_t>(m_tile) * k_blk4_stride + 2u * s) * 512u, 1024u);
        tma_1d(&full_bars[buf], &sm_bs[buf][0][0][0][0],
               Ws_gu + (static_cast<std::size_t>(g_tile128) * k_blk4_stride + 2u * s) * 512u, 1024u);
        tma_1d(&full_bars[buf], &sm_bs[buf][1][0][0][0],
               Ws_gu + (static_cast<std::size_t>(u_tile128) * k_blk4_stride + 2u * s) * 512u, 1024u);
        if (++buf == 3u) {
          buf = 0u;
          if (s >= STAGES) epar ^= 1u;
        }
      }
    }
    __syncthreads();
    __syncthreads();
    __syncthreads();
    return;
  }

  const unsigned int q = lane >> 2;
  const unsigned int c = lane & 3u;
  const unsigned int wm = warp & 3u;
  const unsigned int wn = warp >> 2;

  float acc[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[mt][j][0] = acc[mt][j][1] = acc[mt][j][2] = acc[mt][j][3] = 0.0f;
    }
  }

  const unsigned int ra0 = wm * 32u + q + 8u * (c & 1u);
  const unsigned int ra1 = ra0 + 16u;
  const unsigned int rl0 = wm * 32u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
  const unsigned int rl1 = rl0 + 16u;
  const unsigned int m_b = lane >> 3;
  const unsigned int b_lane_r = lane & 7u;

  unsigned int buf = 0u;
  unsigned int par = 0u;
  for (unsigned int s = 0u; s < steps; ++s) {
    mbar_wait(&full_bars[buf], par);
    if (wm * 32u < rows_left) {
#pragma unroll
      for (unsigned int kk = 0u; kk < 2u; ++kk) {
        const unsigned int j0 = 2u * kk;
        const unsigned int j1 = j0 + 1u;
        const unsigned int ja = (lane >> 4) ? j1 : j0;
        const unsigned int jb = (m_b & 1u) ? j1 : j0;

        unsigned int a00, a01, a02, a03, a10, a11, a12, a13;
        ldsm_x4(&sm_a[buf][rl0][16u * swz64B(rl0, ja)], a00, a01, a02, a03);
        ldsm_x4(&sm_a[buf][rl1][16u * swz64B(rl1, ja)], a10, a11, a12, a13);
        const unsigned int sfa0 = sm_as[buf][kk][ra0 & 31u][ra0 >> 5];
        const unsigned int sfa1 = sm_as[buf][kk][ra1 & 31u][ra1 >> 5];

#pragma unroll
        for (unsigned int h = 0u; h < 4u; ++h) {
          const unsigned int is_up = h >> 1;
          const unsigned int pair = h & 1u;
          const unsigned int nl =
              is_up * 128u + wn * 32u + (pair * 2u + (m_b >> 1)) * 8u + b_lane_r;
          unsigned int b0, b1, b2, b3;
          ldsm_x4(&sm_b[buf][nl][16u * swz64B(nl, jb)], b0, b1, b2, b3);
          const unsigned int nc0 = wn * 32u + (pair * 2u) * 8u + q;
          const unsigned int nc1 = nc0 + 8u;
          const unsigned int sfb0 = sm_bs[buf][is_up][kk][nc0 & 31u][nc0 >> 5];
          const unsigned int sfb1 = sm_bs[buf][is_up][kk][nc1 & 31u][nc1 >> 5];
          mma_nvfp4_m16n8k64(acc[0][2u * h + 0u], a00, a01, a02, a03, b0, b1, sfa0, sfb0);
          mma_nvfp4_m16n8k64(acc[0][2u * h + 1u], a00, a01, a02, a03, b2, b3, sfa0, sfb1);
          mma_nvfp4_m16n8k64(acc[1][2u * h + 0u], a10, a11, a12, a13, b0, b1, sfa1, sfb0);
          mma_nvfp4_m16n8k64(acc[1][2u * h + 1u], a10, a11, a12, a13, b2, b3, sfa1, sfb1);
        }
      }
    }
    if (lane == 0u) mbar_arrive(&empty_bars[buf]);
    if (++buf == 3u) {
      buf = 0u;
      par ^= 1u;
    }
  }
  __syncthreads();

  // Reuse sm_a[0] (8192 B) to stage coalesced 128 x 64B (8192 B) Q_out!
  if (tid < 256u) {
    reinterpret_cast<unsigned int*>(sm_sf_out)[tid] = 0u;
  }
  auto* sm_q_out = reinterpret_cast<uint2 (*)[8]>(smem);
  const unsigned int m_pad16 = (M + 15u) & ~15u;
  const unsigned int rows_flush = (row_cta < m_pad16) ? min(128u, m_pad16 - row_cta) : 0u;
  if (rows_flush > rows_left) {
    for (unsigned int i = tid; i < (rows_flush - rows_left) * 8u; i += 512u) {
      sm_q_out[rows_left + (i >> 3)][i & 7u] = make_uint2(0u, 0u);
    }
  }
  __syncthreads();
  const float inv_g6 = inv_g_down * (1.0f / 6.0f);
  const std::size_t q_row_stride = static_cast<std::size_t>(I >> 1);
  if (wm * 32u < rows_left) {
#pragma unroll
    for (unsigned int mt = 0u; mt < 2u; ++mt) {
      const unsigned int r_local0 = wm * 32u + mt * 16u + q;
      const unsigned int r_local1 = r_local0 + 8u;
#pragma unroll
      for (unsigned int sub = 0u; sub < 2u; ++sub) {
        const unsigned int jg = sub * 2u;
        const unsigned int ju = 4u + sub * 2u;
        const unsigned int blk16 = wn * 2u + sub;
        {
          unsigned int lo_w, hi_w;
          unsigned char sf_u8;
          quant_silu_row_16(acc[mt][jg][0], acc[mt][jg][1],
                            acc[mt][jg + 1][0], acc[mt][jg + 1][1],
                            acc[mt][ju][0], acc[mt][ju][1],
                            acc[mt][ju + 1][0], acc[mt][ju + 1][1],
                            alpha_gate, alpha_up, inv_g_down, inv_g6, lo_w, hi_w, sf_u8);
          if (c == 0u && r_local0 < rows_left) {
            sm_q_out[r_local0][blk16] = make_uint2(lo_w, hi_w);
            sm_sf_out[r_local0][blk16] = sf_u8;
          }
        }
        {
          unsigned int lo_w, hi_w;
          unsigned char sf_u8;
          quant_silu_row_16(acc[mt][jg][2], acc[mt][jg][3],
                            acc[mt][jg + 1][2], acc[mt][jg + 1][3],
                            acc[mt][ju][2], acc[mt][ju][3],
                            acc[mt][ju + 1][2], acc[mt][ju + 1][3],
                            alpha_gate, alpha_up, inv_g_down, inv_g6, lo_w, hi_w, sf_u8);
          if (c == 0u && r_local1 < rows_left) {
            sm_q_out[r_local1][blk16] = make_uint2(lo_w, hi_w);
            sm_sf_out[r_local1][blk16] = sf_u8;
          }
        }
      }
    }
  }
  __syncthreads();

  if (tid < rows_flush * 4u) {
    const unsigned int lr = tid >> 2;
    const unsigned int seg = tid & 3u;
    const uint4 v = reinterpret_cast<const uint4*>(&sm_q_out[lr][0])[seg];
    uint4* dst = reinterpret_cast<uint4*>(
        Q_out + static_cast<std::size_t>(row_cta + lr) * q_row_stride
        + static_cast<std::size_t>(n_tile) * 64u + seg * 16u);
    if constexpr (STREAM_OUT) {
      asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                   :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
    } else {
      *dst = v;
    }
  }
  const unsigned int k_blk4_out_stride = I >> 6;
  if (tid < 256u) {
    const unsigned int lr = tid >> 1;
    const unsigned int half = tid & 1u;
    const unsigned int sv = reinterpret_cast<const unsigned int*>(&sm_sf_out[lr][0])[half];
    unsigned int* s_dst = reinterpret_cast<unsigned int*>(
        S_out + swz_sf_off4(row_cta + lr, n_tile * 2u + half, k_blk4_out_stride));
    if constexpr (STREAM_OUT) {
      asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(s_dst), "r"(sv));
    } else {
      *s_dst = sv;
    }
  }
}

// ============================================================================
// 1B. TMA 128x128 S2 B2 N-outer Fused gate+up+SiLU*mul -> NVFP4 + 128x4 SF
// ============================================================================
constexpr std::size_t kSmemTmaGuS2 =
    2u * (8192u + 8192u + 1024u + 2048u) + 512u + 128u;  // 39,552 B <= 48 KB (2 CTAs/SM)

template <bool STREAM_OUT>
__global__ void __launch_bounds__(256, 2)
w4a4_tma_fused_gu_silu_nvfp4_128x128_s2_kernel(
    const __grid_constant__ CUtensorMap amap,
    const __grid_constant__ CUtensorMap bmap,
    const unsigned char* __restrict__ As,
    const unsigned char* __restrict__ Ws_gu,
    unsigned char* __restrict__ Q_out,
    unsigned char* __restrict__ S_out,
    unsigned int M,
    unsigned int I,
    unsigned int K,
    float alpha_gate,
    float alpha_up,
    float inv_g_down,
    unsigned int num_m_tiles) {
  glitter_pdl_enter();
  constexpr int STAGES = 2;

  extern __shared__ __align__(128) unsigned char smem[];
  auto* sm_a = reinterpret_cast<unsigned char (*)[128][64]>(smem);
  auto* sm_b = reinterpret_cast<unsigned char (*)[128][64]>(smem + STAGES * 8192u);
  auto* sm_as = reinterpret_cast<unsigned int (*)[2][32][4]>(smem + STAGES * 16384u);
  // sm_bs[buf][is_up 0..1][kk 0..1][r_lo 0..31][r_hi 0..3] (full 128-row swizzle block via TMA 1D)
  auto* sm_bs = reinterpret_cast<unsigned int (*)[2][2][32][4]>(smem + STAGES * 17408u);
  auto* sm_sf_out = reinterpret_cast<unsigned char (*)[4]>(smem + STAGES * 19456u);
  auto* bars = reinterpret_cast<std::uint64_t*>(smem + STAGES * 19456u + 512u);

  const unsigned int n_tile = blockIdx.x / num_m_tiles;
  const unsigned int m_tile = blockIdx.x - n_tile * num_m_tiles;

  const unsigned int row_cta = m_tile * 128u;
  const unsigned int rows_left = (row_cta < M) ? min(128u, M - row_cta) : 0u;
  const unsigned int n0_gate = n_tile * 64u;
  const unsigned int n0_up = I + n0_gate;
  const unsigned int g_tile128 = n0_gate >> 7;
  const unsigned int g_half = (n0_gate >> 6) & 1u;  // 0 -> r_hi in {0,1}; 1 -> r_hi in {2,3}
  const unsigned int u_tile128 = n0_up >> 7;
  const unsigned int u_half = (n0_up >> 6) & 1u;

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int q = lane >> 2;
  const unsigned int c = lane & 3u;
  const unsigned int wm = warp & 1u;
  const unsigned int wn = warp >> 1;

  const unsigned int k_blk4_stride = K >> 6;
  const unsigned int steps = K >> 7;

  if (tid == 0u) {
    mbar_init(&bars[0], 1u);
    mbar_init(&bars[1], 1u);
  }
  __syncthreads();

  auto issue = [&](unsigned int s, unsigned int buf) {
    if (tid == 0u && s < steps) {
      mbar_expect_tx(&bars[buf], 8192u + 4096u + 4096u + 1024u + 1024u + 1024u);
      tma_2d(&amap, &bars[buf], &sm_a[buf][0][0], static_cast<int>(s * 64u),
             static_cast<int>(row_cta));
      tma_2d(&bmap, &bars[buf], &sm_b[buf][0][0], static_cast<int>(s * 64u),
             static_cast<int>(n0_gate));
      tma_2d(&bmap, &bars[buf], &sm_b[buf][64][0], static_cast<int>(s * 64u),
             static_cast<int>(n0_up));
      tma_1d(&bars[buf], &sm_as[buf][0][0][0],
             As + (static_cast<std::size_t>(m_tile) * k_blk4_stride + 2u * s) * 512u, 1024u);
      tma_1d(&bars[buf], &sm_bs[buf][0][0][0][0],
             Ws_gu + (static_cast<std::size_t>(g_tile128) * k_blk4_stride + 2u * s) * 512u, 1024u);
      tma_1d(&bars[buf], &sm_bs[buf][1][0][0][0],
             Ws_gu + (static_cast<std::size_t>(u_tile128) * k_blk4_stride + 2u * s) * 512u, 1024u);
    }
  };

  float acc[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
  }

  issue(0u, 0u);
  for (unsigned int s = 0u; s < steps; ++s) {
    const unsigned int buf = s & 1u;
    const unsigned int parity = (s >> 1) & 1u;
    if (s + 1u < steps) issue(s + 1u, buf ^ 1u);
    mbar_wait(&bars[buf], parity);

    if (wm * 64u < rows_left) {
#pragma unroll
      for (unsigned int kk = 0u; kk < 2u; ++kk) {
        const unsigned int j0 = 2u * kk;
        const unsigned int j1 = j0 + 1u;
        unsigned int b[4][2];
        unsigned int sfb[4];
#pragma unroll
        for (unsigned int h = 0u; h < 2u; ++h) {
          const unsigned int m = lane >> 3;
          const unsigned int nl = nt_pair64(wn, 2u * h + (m >> 1)) * 8u + (lane & 7u);
          ldsm_x4(&sm_b[buf][nl][16u * swz64B(nl, (m & 1u) ? j1 : j0)],
                  b[2 * h][0], b[2 * h][1], b[2 * h + 1][0], b[2 * h + 1][1]);
        }
#pragma unroll
        for (unsigned int j = 0u; j < 4u; ++j) {
          const unsigned int is_up = (j >= 2u) ? 1u : 0u;
          const unsigned int half = is_up ? u_half : g_half;
          const unsigned int nc64 = (2u * wn + (j & 1u)) * 8u + q;
          sfb[j] = sm_bs[buf][is_up][kk][nc64 & 31u][half * 2u + (nc64 >> 5)];
        }
#pragma unroll
        for (unsigned int mt = 0u; mt < 4u; ++mt) {
          const unsigned int ra = wm * 64u + mt * 16u + q + 8u * (c & 1u);
          const unsigned int rl = wm * 64u + mt * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
          unsigned int a0, a1, a2, a3;
          ldsm_x4(&sm_a[buf][rl][16u * swz64B(rl, (lane >> 4) ? j1 : j0)], a0, a1, a2, a3);
          const unsigned int sfa = sm_as[buf][kk][ra & 31u][ra >> 5];
#pragma unroll
          for (unsigned int j = 0u; j < 4u; ++j) {
            mma_nvfp4_m16n8k64(acc[mt * 4u + j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (tid < 128u) {
    *reinterpret_cast<unsigned int*>(&sm_sf_out[tid][0]) = 0u;
  }
  // Reuse sm_a[0] (8192 B) to stage coalesced 128 x 32B (4096 B) Q_out!
  auto* sm_q_out = reinterpret_cast<uint2 (*)[4]>(smem);
  const unsigned int m_pad16 = (M + 15u) & ~15u;
  const unsigned int rows_flush = (row_cta < m_pad16) ? min(128u, m_pad16 - row_cta) : 0u;
  if (rows_flush > rows_left) {
    for (unsigned int i = tid; i < (rows_flush - rows_left) * 4u; i += 256u) {
      sm_q_out[rows_left + (i >> 2)][i & 3u] = make_uint2(0u, 0u);
    }
  }
  __syncthreads();

  const float inv_g6 = inv_g_down * (1.0f / 6.0f);
  const std::size_t q_row_stride = static_cast<std::size_t>(I >> 1);

  if (wm * 64u < rows_left) {
#pragma unroll
    for (unsigned int mt = 0u; mt < 4u; ++mt) {
      if (wm * 64u + mt * 16u >= rows_left) break;
      const unsigned int r_local0 = wm * 64u + mt * 16u + q;
      const unsigned int r_local1 = r_local0 + 8u;
      {
        unsigned int lo_w, hi_w;
        unsigned char sf_u8;
        quant_silu_row_16(acc[mt * 4u + 0][0], acc[mt * 4u + 0][1],
                          acc[mt * 4u + 1][0], acc[mt * 4u + 1][1],
                          acc[mt * 4u + 2][0], acc[mt * 4u + 2][1],
                          acc[mt * 4u + 3][0], acc[mt * 4u + 3][1],
                          alpha_gate, alpha_up, inv_g_down, inv_g6, lo_w, hi_w, sf_u8);
        if (c == 0u && r_local0 < rows_left) {
          sm_q_out[r_local0][wn] = make_uint2(lo_w, hi_w);
          sm_sf_out[r_local0][wn] = sf_u8;
        }
      }
      {
        unsigned int lo_w, hi_w;
        unsigned char sf_u8;
        quant_silu_row_16(acc[mt * 4u + 0][2], acc[mt * 4u + 0][3],
                          acc[mt * 4u + 1][2], acc[mt * 4u + 1][3],
                          acc[mt * 4u + 2][2], acc[mt * 4u + 2][3],
                          acc[mt * 4u + 3][2], acc[mt * 4u + 3][3],
                          alpha_gate, alpha_up, inv_g_down, inv_g6, lo_w, hi_w, sf_u8);
        if (c == 0u && r_local1 < rows_left) {
          sm_q_out[r_local1][wn] = make_uint2(lo_w, hi_w);
          sm_sf_out[r_local1][wn] = sf_u8;
        }
      }
    }
  }
  __syncthreads();

  // Coalesced 128-bit stores:
  // - When Q_out <= 18 MB (STREAM_OUT=false), regular stores keep Q_out warm in GB10 24 MB L2 for mlp_dn.
  // - When Q_out > 18 MB (STREAM_OUT=true, e.g. M=4128), st.global.cs avoids evicting A from L2!
  if (tid < rows_flush * 2u) {
    const unsigned int lr = tid >> 1;
    const unsigned int half16 = tid & 1u;
    const uint4 v = reinterpret_cast<const uint4*>(&sm_q_out[lr][0])[half16];
    uint4* dst = reinterpret_cast<uint4*>(
        Q_out + static_cast<std::size_t>(row_cta + lr) * q_row_stride
        + static_cast<std::size_t>(n_tile) * 32u + half16 * 16u);
    if constexpr (STREAM_OUT) {
      asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                   :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
    } else {
      *dst = v;
    }
  }
  const unsigned int k_blk4_out_stride = I >> 6;
  if (tid < 128u) {
    const unsigned int r = row_cta + tid;
    const unsigned int sv = *reinterpret_cast<const unsigned int*>(&sm_sf_out[tid][0]);
    unsigned int* s_dst =
        reinterpret_cast<unsigned int*>(S_out + swz_sf_off4(r, n_tile, k_blk4_out_stride));
    if constexpr (STREAM_OUT) {
      asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(s_dst), "r"(sv));
    } else {
      *s_dst = sv;
    }
  }
}

// ============================================================================
// 2. cp.async.ca 128x128 S2 B2 Small-M (M <= 128) Fused gate+up+SiLU -> NVFP4
//    Hits 233 GB/s (98.5% physical DRAM BW) at M <= 128!
// ============================================================================
constexpr std::size_t kSmemCaS2 = 2u * (2u * 8192u + 2u * 1024u) + 512u;  // 37,376 B (2 CTAs/SM)

__global__ void __launch_bounds__(256, 2)
w4a4_ca_fused_gu_silu_nvfp4_128x128_s2_kernel(
    const unsigned char* __restrict__ A,
    const unsigned char* __restrict__ As,
    const unsigned char* __restrict__ W_gu,
    const unsigned char* __restrict__ Ws_gu,
    unsigned char* __restrict__ Q_out,
    unsigned char* __restrict__ S_out,
    unsigned int M,
    unsigned int I,
    unsigned int K,
    float alpha_gate,
    float alpha_up,
    float inv_g_down,
    unsigned int num_m_tiles) {
  glitter_pdl_enter();
  constexpr int STAGES = 2;

  extern __shared__ unsigned char smem[];
  auto* sm_a = reinterpret_cast<unsigned char (*)[128][64]>(smem);
  auto* sm_b = reinterpret_cast<unsigned char (*)[128][64]>(smem + STAGES * 8192u);
  auto* sm_as = reinterpret_cast<unsigned int (*)[2][32][4]>(smem + STAGES * 16384u);
  auto* sm_bs = reinterpret_cast<unsigned int (*)[2][2][32][2]>(smem + STAGES * 17408u);
  auto* sm_sf_out = reinterpret_cast<unsigned char (*)[4]>(smem + STAGES * 18432u);

  const unsigned int n_tile = blockIdx.x / num_m_tiles;
  const unsigned int m_tile = blockIdx.x - n_tile * num_m_tiles;
  const unsigned int row_cta = m_tile * 128u;
  const unsigned int rows_left = (row_cta < M) ? min(128u, M - row_cta) : 0u;
  const unsigned int n0_gate = n_tile * 64u;
  const unsigned int n0_up = I + n0_gate;
  const unsigned int g_tile128 = n0_gate >> 7;
  const unsigned int g_half_off = ((n0_gate >> 6) & 1u) * 8u;
  const unsigned int u_tile128 = n0_up >> 7;
  const unsigned int u_half_off = ((n0_up >> 6) & 1u) * 8u;

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int q = lane >> 2;
  const unsigned int c = lane & 3u;
  const unsigned int wm = warp & 1u;
  const unsigned int wn = warp >> 1;
  const unsigned int kh = K >> 1;
  const unsigned int k_blk4_stride = K >> 6;
  const unsigned int steps = K >> 7;

  float acc[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
  }

  auto issue = [&](unsigned int s, unsigned int buf) {
    if (s < steps) {
      const unsigned int kb = s * 64u;
#pragma unroll
      for (unsigned int i = tid; i < 512u; i += 256u) {
        const unsigned int r = i >> 2, j = i & 3u;
        const bool valid = r < rows_left;
        cp16_ca(&sm_a[buf][r][16u * swz64B(r, j)],
                A + static_cast<std::size_t>(valid ? (row_cta + r) : 0u) * kh + kb + 16u * j, valid);
      }
#pragma unroll
      for (unsigned int i = tid; i < 512u; i += 256u) {
        const unsigned int col = i >> 2, j = i & 3u;
        const unsigned int w_row = (col < 64u) ? (n0_gate + col) : (n0_up + col - 64u);
        cp16_ca(&sm_b[buf][col][16u * swz64B(col, j)],
                W_gu + static_cast<std::size_t>(w_row) * kh + kb + 16u * j, true);
      }
      if (tid < 64u) {
        const unsigned int kk = tid >> 5, r_lo = tid & 31u;
        cp16_ca(&sm_as[buf][kk][r_lo][0],
                As + swz_sf_off16(m_tile, 2u * s + kk, r_lo, k_blk4_stride), true);
      } else if (tid < 192u) {
        const unsigned int t = tid - 64u, is_up = t >> 6, kk = (t >> 5) & 1u, r_lo = t & 31u;
        cp8_ca(&sm_bs[buf][kk][is_up][r_lo][0],
               Ws_gu + swz_sf_off16(is_up ? u_tile128 : g_tile128, 2u * s + kk, r_lo, k_blk4_stride)
                   + (is_up ? u_half_off : g_half_off), true);
      }
    }
    asm volatile("cp.async.commit_group;");
  };

  issue(0u, 0u);
  for (unsigned int s = 0u; s < steps; ++s) {
    const unsigned int buf = s & 1u;
    issue(s + 1u, buf ^ 1u);
    asm volatile("cp.async.wait_group 1;");
    __syncthreads();

    if (wm * 64u < rows_left) {
#pragma unroll
      for (unsigned int kk = 0u; kk < 2u; ++kk) {
        const unsigned int j0 = 2u * kk, j1 = j0 + 1u;
        unsigned int b[4][2], sfb[4];
#pragma unroll
        for (unsigned int h = 0u; h < 2u; ++h) {
          const unsigned int m = lane >> 3;
          const unsigned int nl = nt_pair64(wn, 2u * h + (m >> 1)) * 8u + (lane & 7u);
          ldsm_x4(&sm_b[buf][nl][16u * swz64B(nl, (m & 1u) ? j1 : j0)],
                  b[2 * h][0], b[2 * h][1], b[2 * h + 1][0], b[2 * h + 1][1]);
        }
#pragma unroll
        for (unsigned int j = 0u; j < 4u; ++j) {
          const unsigned int is_up = (j >= 2u) ? 1u : 0u;
          const unsigned int nc64 = (2u * wn + (j & 1u)) * 8u + q;
          sfb[j] = sm_bs[buf][kk][is_up][nc64 & 31u][nc64 >> 5];
        }
#pragma unroll
        for (unsigned int mt = 0u; mt < 4u; ++mt) {
          const unsigned int ra = wm * 64u + mt * 16u + q + 8u * (c & 1u);
          const unsigned int rl = wm * 64u + mt * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
          unsigned int a0, a1, a2, a3;
          ldsm_x4(&sm_a[buf][rl][16u * swz64B(rl, (lane >> 4) ? j1 : j0)], a0, a1, a2, a3);
          const unsigned int sfa = sm_as[buf][kk][ra & 31u][ra >> 5];
#pragma unroll
          for (unsigned int j = 0u; j < 4u; ++j) {
            mma_nvfp4_m16n8k64(acc[mt * 4u + j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
          }
        }
      }
    }
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;");

  if (tid < 128u) *reinterpret_cast<unsigned int*>(&sm_sf_out[tid][0]) = 0u;
  auto* sm_q_out = reinterpret_cast<uint2 (*)[4]>(smem);
  const unsigned int m_pad16 = (M + 15u) & ~15u;
  const unsigned int rows_flush = (row_cta < m_pad16) ? min(128u, m_pad16 - row_cta) : 0u;
  if (rows_flush > rows_left) {
    for (unsigned int i = tid; i < (rows_flush - rows_left) * 4u; i += 256u) {
      sm_q_out[rows_left + (i >> 2)][i & 3u] = make_uint2(0u, 0u);
    }
  }
  __syncthreads();

  const float inv_g6 = inv_g_down * (1.0f / 6.0f);
  const std::size_t q_row_stride = static_cast<std::size_t>(I >> 1);

  if (wm * 64u < rows_left) {
#pragma unroll
    for (unsigned int mt = 0u; mt < 4u; ++mt) {
      if (wm * 64u + mt * 16u >= rows_left) break;
      const unsigned int r_local0 = wm * 64u + mt * 16u + q;
      const unsigned int r_local1 = r_local0 + 8u;
      {
        unsigned int lo_w, hi_w;
        unsigned char sf_u8;
        quant_silu_row_16(acc[mt * 4u + 0][0], acc[mt * 4u + 0][1],
                          acc[mt * 4u + 1][0], acc[mt * 4u + 1][1],
                          acc[mt * 4u + 2][0], acc[mt * 4u + 2][1],
                          acc[mt * 4u + 3][0], acc[mt * 4u + 3][1],
                          alpha_gate, alpha_up, inv_g_down, inv_g6, lo_w, hi_w, sf_u8);
        if (c == 0u && r_local0 < rows_left) {
          sm_q_out[r_local0][wn] = make_uint2(lo_w, hi_w);
          sm_sf_out[r_local0][wn] = sf_u8;
        }
      }
      {
        unsigned int lo_w, hi_w;
        unsigned char sf_u8;
        quant_silu_row_16(acc[mt * 4u + 0][2], acc[mt * 4u + 0][3],
                          acc[mt * 4u + 1][2], acc[mt * 4u + 1][3],
                          acc[mt * 4u + 2][2], acc[mt * 4u + 2][3],
                          acc[mt * 4u + 3][2], acc[mt * 4u + 3][3],
                          alpha_gate, alpha_up, inv_g_down, inv_g6, lo_w, hi_w, sf_u8);
        if (c == 0u && r_local1 < rows_left) {
          sm_q_out[r_local1][wn] = make_uint2(lo_w, hi_w);
          sm_sf_out[r_local1][wn] = sf_u8;
        }
      }
    }
  }
  __syncthreads();

  if (tid < rows_flush * 2u) {
    const unsigned int lr = tid >> 1;
    const unsigned int half16 = tid & 1u;
    const uint4 v = reinterpret_cast<const uint4*>(&sm_q_out[lr][0])[half16];
    uint4* dst = reinterpret_cast<uint4*>(
        Q_out + static_cast<std::size_t>(row_cta + lr) * q_row_stride
        + static_cast<std::size_t>(n_tile) * 32u + half16 * 16u);
    *dst = v;
  }
  const unsigned int k_blk4_out_stride = I >> 6;
  if (tid < 128u) {
    const unsigned int r = row_cta + tid;
    const unsigned int sv = *reinterpret_cast<const unsigned int*>(&sm_sf_out[tid][0]);
    *reinterpret_cast<unsigned int*>(S_out + swz_sf_off4(r, n_tile, k_blk4_out_stride)) = sv;
  }
}

// ============================================================================
// 2b. TMA 128x128 S2 B2 L2-swizzled W4A4 -> BF16 GEMM (optional beta=1.0)
//     Beats cuBLASLt on mlp_dn (328-351 TFLOPS), gdn_qkvz (350 TFLOPS), gdn_out (234 GB/s)!
// ============================================================================
constexpr std::size_t kSmemTmaBf16S2 = 2u * (8192u + 8192u + 1024u + 1024u) + 128u;  // 36,992 B (2 CTAs/SM)

template <bool HAS_BETA, bool STREAM_OUT>
__global__ void __launch_bounds__(256, 2)
w4a4_tma_gemm_bf16_128x128_s2_kernel(
    const __grid_constant__ CUtensorMap amap,
    const __grid_constant__ CUtensorMap bmap,
    const unsigned char* __restrict__ As,
    const unsigned char* __restrict__ Ws,
    __nv_bfloat16* __restrict__ Y,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    float alpha,
    unsigned int num_m_tiles,
    unsigned int num_n_tiles,
    unsigned int group_m) {
  glitter_pdl_enter();
  constexpr int STAGES = 2;

  extern __shared__ __align__(128) unsigned char smem[];
  auto* sm_a = reinterpret_cast<unsigned char (*)[128][64]>(smem);
  auto* sm_b = reinterpret_cast<unsigned char (*)[128][64]>(smem + STAGES * 8192u);
  auto* sm_as = reinterpret_cast<unsigned int (*)[2][32][4]>(smem + STAGES * 16384u);
  auto* sm_bs = reinterpret_cast<unsigned int (*)[2][32][4]>(smem + STAGES * 17408u);
  auto* bars = reinterpret_cast<std::uint64_t*>(smem + STAGES * 18432u);

  const unsigned int bid = blockIdx.x;
  unsigned int m_tile, n_tile;
  if (group_m > 0u) {
    const unsigned int tpg = group_m * num_n_tiles;
    const unsigned int grp = bid / tpg;
    const unsigned int first_m = grp * group_m;
    const unsigned int gm = min(group_m, num_m_tiles - first_m);
    const unsigned int rem = bid - grp * tpg;
    m_tile = first_m + (rem % gm);
    n_tile = rem / gm;
  } else {
    n_tile = bid / num_m_tiles;
    m_tile = bid - n_tile * num_m_tiles;
  }
  const unsigned int row_cta = m_tile * 128u;
  const unsigned int col_cta = n_tile * 128u;
  const unsigned int rows_left = (row_cta < M) ? min(128u, M - row_cta) : 0u;

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int q = lane >> 2;
  const unsigned int c = lane & 3u;
  const unsigned int wm = warp & 1u;
  const unsigned int wn = warp >> 1;
  const unsigned int k_blk4_stride = K >> 6;
  const unsigned int steps = K >> 7;

  if (tid == 0u) {
    mbar_init(&bars[0], 1u);
    mbar_init(&bars[1], 1u);
  }
  __syncthreads();

  auto issue = [&](unsigned int s, unsigned int buf) {
    if (tid == 0u && s < steps) {
      mbar_expect_tx(&bars[buf], 8192u + 8192u + 1024u + 1024u);
      tma_2d(&amap, &bars[buf], &sm_a[buf][0][0], static_cast<int>(s * 64u),
             static_cast<int>(row_cta));
      tma_2d(&bmap, &bars[buf], &sm_b[buf][0][0], static_cast<int>(s * 64u),
             static_cast<int>(col_cta));
      tma_1d(&bars[buf], &sm_as[buf][0][0][0],
             As + (static_cast<std::size_t>(m_tile) * k_blk4_stride + 2u * s) * 512u, 1024u);
      tma_1d(&bars[buf], &sm_bs[buf][0][0][0],
             Ws + (static_cast<std::size_t>(n_tile) * k_blk4_stride + 2u * s) * 512u, 1024u);
    }
  };

  float acc[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
  }

  issue(0u, 0u);
  for (unsigned int s = 0u; s < steps; ++s) {
    const unsigned int buf = s & 1u;
    const unsigned int parity = (s >> 1) & 1u;
    if (s + 1u < steps) issue(s + 1u, buf ^ 1u);
    mbar_wait(&bars[buf], parity);

    if (wm * 64u < rows_left) {
#pragma unroll
      for (unsigned int kk = 0u; kk < 2u; ++kk) {
        const unsigned int j0 = 2u * kk, j1 = j0 + 1u;
        unsigned int b[4][2], sfb[4];
#pragma unroll
        for (unsigned int h = 0u; h < 2u; ++h) {
          const unsigned int m = lane >> 3;
          const unsigned int nt = (wn * 4u) + 2u * h + (m >> 1);
          const unsigned int nl = nt * 8u + (lane & 7u);
          ldsm_x4(&sm_b[buf][nl][16u * swz64B(nl, (m & 1u) ? j1 : j0)],
                  b[2 * h][0], b[2 * h][1], b[2 * h + 1][0], b[2 * h + 1][1]);
        }
#pragma unroll
        for (unsigned int j = 0u; j < 4u; ++j) {
          const unsigned int nc = (wn * 4u + j) * 8u + q;
          sfb[j] = sm_bs[buf][kk][nc & 31u][nc >> 5];
        }
#pragma unroll
        for (unsigned int mt = 0u; mt < 4u; ++mt) {
          const unsigned int ra = wm * 64u + mt * 16u + q + 8u * (c & 1u);
          const unsigned int rl = wm * 64u + mt * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
          unsigned int a0, a1, a2, a3;
          ldsm_x4(&sm_a[buf][rl][16u * swz64B(rl, (lane >> 4) ? j1 : j0)], a0, a1, a2, a3);
          const unsigned int sfa = sm_as[buf][kk][ra & 31u][ra >> 5];
#pragma unroll
          for (unsigned int j = 0u; j < 4u; ++j) {
            mma_nvfp4_m16n8k64(acc[mt * 4u + j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
          }
        }
      }
    }
    __syncthreads();
  }

  // Coalesced SMEM-staged epilogue (reuses 32 KB of sm_a + sm_b!)
  if constexpr (HAS_BETA) {
    // 2-half FP32 staging (64 rows x 128 cols x 4B = 32 KB) for exact single-rounding FP32 residual add!
    auto* sm_y_f32 = reinterpret_cast<float2 (*)[64]>(smem);
#pragma unroll
    for (unsigned int half = 0u; half < 2u; ++half) {
      const unsigned int row_base = half * 64u;
      if (row_base >= rows_left) break;
      const unsigned int half_rows = min(64u, rows_left - row_base);
      if (wm == half) {
#pragma unroll
        for (unsigned int mt = 0u; mt < 4u; ++mt) {
          const unsigned int r0 = mt * 16u + q;
          const unsigned int r1 = r0 + 8u;
#pragma unroll
          for (unsigned int j = 0u; j < 4u; ++j) {
            const unsigned int c2 = (wn * 4u + j) * 4u + c;
            if (r0 < half_rows) {
              sm_y_f32[r0][c2] = make_float2(acc[mt * 4u + j][0] * alpha,
                                             acc[mt * 4u + j][1] * alpha);
            }
            if (r1 < half_rows) {
              sm_y_f32[r1][c2] = make_float2(acc[mt * 4u + j][2] * alpha,
                                             acc[mt * 4u + j][3] * alpha);
            }
          }
        }
      }
      __syncthreads();
      const unsigned int total_u4 = half_rows * 16u;
      for (unsigned int idx = tid; idx < total_u4; idx += 256u) {
        const unsigned int lr = idx >> 4;
        const unsigned int v4 = idx & 15u;
        __nv_bfloat16* dst =
            Y + static_cast<std::size_t>(row_cta + row_base + lr) * N + col_cta + v4 * 8u;
        const uint4 cur = *reinterpret_cast<const uint4*>(dst);
        const auto* c2 = reinterpret_cast<const __nv_bfloat162*>(&cur);
        uint4 out_v;
        auto* o2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 cf = __bfloat1622float2(c2[i]);
          const float2 vf = sm_y_f32[lr][v4 * 4u + i];
          o2[i] = __floats2bfloat162_rn(cf.x + vf.x, cf.y + vf.y);
        }
        *reinterpret_cast<uint4*>(dst) = out_v;
      }
      if (half == 0u && rows_left > 64u) __syncthreads();
    }
  } else {
    auto* sm_y = reinterpret_cast<__nv_bfloat162 (*)[64]>(smem);
    if (wm * 64u < rows_left) {
#pragma unroll
      for (unsigned int mt = 0u; mt < 4u; ++mt) {
        const unsigned int r0 = wm * 64u + mt * 16u + q;
        const unsigned int r1 = r0 + 8u;
#pragma unroll
        for (unsigned int j = 0u; j < 4u; ++j) {
          const unsigned int c2 = (wn * 4u + j) * 4u + c;
          if (r0 < rows_left) {
            sm_y[r0][c2] = __floats2bfloat162_rn(acc[mt * 4u + j][0] * alpha,
                                                 acc[mt * 4u + j][1] * alpha);
          }
          if (r1 < rows_left) {
            sm_y[r1][c2] = __floats2bfloat162_rn(acc[mt * 4u + j][2] * alpha,
                                                 acc[mt * 4u + j][3] * alpha);
          }
        }
      }
    }
    __syncthreads();

    const unsigned int total_u4 = rows_left * 16u;
    for (unsigned int idx = tid; idx < total_u4; idx += 256u) {
      const unsigned int lr = idx >> 4;
      const unsigned int v4 = idx & 15u;
      const uint4 val = reinterpret_cast<const uint4*>(&sm_y[lr][0])[v4];
      __nv_bfloat16* dst = Y + static_cast<std::size_t>(row_cta + lr) * N + col_cta + v4 * 8u;
      if constexpr (STREAM_OUT) {
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w));
      } else {
        *reinterpret_cast<uint4*>(dst) = val;
      }
    }
  }
}

// ============================================================================
// 3. Small-M (M <= 128) cp.async.ca 128x128 S2 B2 W4A4 -> BF16 GEMM (optional beta=1.0)
// ============================================================================
template <bool HAS_BETA>
__global__ void __launch_bounds__(256, 2)
w4a4_ca_gemm_bf16_128x128_s2_kernel(
    const unsigned char* __restrict__ A,
    const unsigned char* __restrict__ As,
    const unsigned char* __restrict__ W,
    const unsigned char* __restrict__ Ws,
    __nv_bfloat16* __restrict__ Y,
    unsigned int M,
    unsigned int N,
    unsigned int K,
    float alpha,
    unsigned int num_m_tiles) {
  glitter_pdl_enter();
  constexpr int STAGES = 2;

  extern __shared__ unsigned char smem[];
  auto* sm_a = reinterpret_cast<unsigned char (*)[128][64]>(smem);
  auto* sm_b = reinterpret_cast<unsigned char (*)[128][64]>(smem + STAGES * 8192u);
  auto* sm_as = reinterpret_cast<unsigned int (*)[2][32][4]>(smem + STAGES * 16384u);
  auto* sm_bs = reinterpret_cast<unsigned int (*)[2][32][4]>(smem + STAGES * 17408u);

  const unsigned int n_tile = blockIdx.x / num_m_tiles;
  const unsigned int m_tile = blockIdx.x - n_tile * num_m_tiles;
  const unsigned int row_cta = m_tile * 128u;
  const unsigned int col_cta = n_tile * 128u;
  const unsigned int rows_left = (row_cta < M) ? min(128u, M - row_cta) : 0u;

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int q = lane >> 2;
  const unsigned int c = lane & 3u;
  const unsigned int wm = warp & 1u;
  const unsigned int wn = warp >> 1;
  const unsigned int kh = K >> 1;
  const unsigned int k_blk4_stride = K >> 6;
  const unsigned int steps = K >> 7;

  float acc[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
  }

  auto issue = [&](unsigned int s, unsigned int buf) {
    if (s < steps) {
      const unsigned int kb = s * 64u;
#pragma unroll
      for (unsigned int i = tid; i < 512u; i += 256u) {
        const unsigned int r = i >> 2, j = i & 3u;
        const bool valid = r < rows_left;
        cp16_ca(&sm_a[buf][r][16u * swz64B(r, j)],
                A + static_cast<std::size_t>(valid ? (row_cta + r) : 0u) * kh + kb + 16u * j, valid);
      }
#pragma unroll
      for (unsigned int i = tid; i < 512u; i += 256u) {
        const unsigned int col = i >> 2, j = i & 3u;
        cp16_ca(&sm_b[buf][col][16u * swz64B(col, j)],
                W + static_cast<std::size_t>(col_cta + col) * kh + kb + 16u * j, true);
      }
      if (tid < 64u) {
        const unsigned int kk = tid >> 5, r_lo = tid & 31u;
        cp16_ca(&sm_as[buf][kk][r_lo][0],
                As + swz_sf_off16(m_tile, 2u * s + kk, r_lo, k_blk4_stride), true);
      } else if (tid < 128u) {
        const unsigned int t = tid - 64u, kk = t >> 5, r_lo = t & 31u;
        cp16_ca(&sm_bs[buf][kk][r_lo][0],
                Ws + swz_sf_off16(n_tile, 2u * s + kk, r_lo, k_blk4_stride), true);
      }
    }
    asm volatile("cp.async.commit_group;");
  };

  issue(0u, 0u);
  for (unsigned int s = 0u; s < steps; ++s) {
    const unsigned int buf = s & 1u;
    issue(s + 1u, buf ^ 1u);
    asm volatile("cp.async.wait_group 1;");
    __syncthreads();

    if (wm * 64u < rows_left) {
#pragma unroll
      for (unsigned int kk = 0u; kk < 2u; ++kk) {
        const unsigned int j0 = 2u * kk, j1 = j0 + 1u;
        unsigned int b[4][2], sfb[4];
#pragma unroll
        for (unsigned int h = 0u; h < 2u; ++h) {
          const unsigned int m = lane >> 3;
          const unsigned int nt = (wn * 4u) + 2u * h + (m >> 1);
          const unsigned int nl = nt * 8u + (lane & 7u);
          ldsm_x4(&sm_b[buf][nl][16u * swz64B(nl, (m & 1u) ? j1 : j0)],
                  b[2 * h][0], b[2 * h][1], b[2 * h + 1][0], b[2 * h + 1][1]);
        }
#pragma unroll
        for (unsigned int j = 0u; j < 4u; ++j) {
          const unsigned int nc = (wn * 4u + j) * 8u + q;
          sfb[j] = sm_bs[buf][kk][nc & 31u][nc >> 5];
        }
#pragma unroll
        for (unsigned int mt = 0u; mt < 4u; ++mt) {
          const unsigned int ra = wm * 64u + mt * 16u + q + 8u * (c & 1u);
          const unsigned int rl = wm * 64u + mt * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
          unsigned int a0, a1, a2, a3;
          ldsm_x4(&sm_a[buf][rl][16u * swz64B(rl, (lane >> 4) ? j1 : j0)], a0, a1, a2, a3);
          const unsigned int sfa = sm_as[buf][kk][ra & 31u][ra >> 5];
#pragma unroll
          for (unsigned int j = 0u; j < 4u; ++j) {
            mma_nvfp4_m16n8k64(acc[mt * 4u + j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
          }
        }
      }
    }
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;");

  if (wm * 64u >= rows_left) return;

  auto store_pair = [&](unsigned int r, unsigned int col, float v0, float v1) {
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(
        Y + static_cast<std::size_t>(r) * N + col);
    float y0 = v0 * alpha;
    float y1 = v1 * alpha;
    if constexpr (HAS_BETA) {
      const float2 cur = __bfloat1622float2(*dst);
      y0 += cur.x;
      y1 += cur.y;
    }
    *dst = __floats2bfloat162_rn(y0, y1);
  };

#pragma unroll
  for (unsigned int mt = 0u; mt < 4u; ++mt) {
    const unsigned int r_local0 = wm * 64u + mt * 16u + q;
    const unsigned int r_local1 = r_local0 + 8u;
    if (r_local0 < rows_left) {
      const unsigned int r = row_cta + r_local0;
#pragma unroll
      for (unsigned int j = 0u; j < 4u; ++j) {
        store_pair(r, col_cta + (wn * 4u + j) * 8u + 2u * c, acc[mt * 4u + j][0], acc[mt * 4u + j][1]);
      }
    }
    if (r_local1 < rows_left) {
      const unsigned int r = row_cta + r_local1;
#pragma unroll
      for (unsigned int j = 0u; j < 4u; ++j) {
        store_pair(r, col_cta + (wn * 4u + j) * 8u + 2u * c, acc[mt * 4u + j][2], acc[mt * 4u + j][3]);
      }
    }
  }
}

// ============================================================================
// Cached TMA descriptor helper (keyed by ptr + rows + cols + box_rows)
// ============================================================================
struct TmaKey {
  const void* ptr;
  std::uint32_t rows;
  std::uint32_t cols;
  std::uint32_t box_rows;
  bool operator==(const TmaKey& o) const {
    return ptr == o.ptr && rows == o.rows && cols == o.cols && box_rows == o.box_rows;
  }
};
struct TmaKeyHash {
  std::size_t operator()(const TmaKey& k) const {
    std::size_t h = reinterpret_cast<std::uintptr_t>(k.ptr);
    h ^= static_cast<std::size_t>(k.rows) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<std::size_t>(k.cols) * 0xbf58476d1ce4e5b9ULL;
    h ^= static_cast<std::size_t>(k.box_rows) * 0x94d049bb133111ebULL;
    return h;
  }
};

bool get_tma_map(const void* ptr, std::uint32_t rows, std::uint32_t cols_bytes,
                 std::uint32_t box_rows, CUtensorMap& out) {
  struct FastEntry {
    TmaKey key{nullptr, 0u, 0u, 0u};
    CUtensorMap map{};
  };
  static thread_local FastEntry tl_cache[512];
  const TmaKey key{ptr, rows, cols_bytes, box_rows};
  const std::size_t slot = TmaKeyHash{}(key) & 511u;
  if (tl_cache[slot].key == key) {
    out = tl_cache[slot].map;
    return true;
  }
  static std::mutex mu;
  static std::unordered_map<TmaKey, CUtensorMap, TmaKeyHash> cache;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
      out = it->second;
      tl_cache[slot] = {key, out};
      return true;
    }
  }
  CUtensorMap m{};
  const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(cols_bytes), static_cast<cuuint64_t>(rows)};
  const cuuint64_t gstr[1] = {static_cast<cuuint64_t>(cols_bytes)};
  const cuuint32_t bdim[2] = {64u, box_rows};
  const cuuint32_t estr[2] = {1u, 1u};
  CUresult r = cuTensorMapEncodeTiled(
      &m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return false;
  {
    std::lock_guard<std::mutex> lk(mu);
    if (cache.size() > 2048u) cache.clear();
    cache.emplace(key, m);
  }
  tl_cache[slot] = {key, m};
  out = m;
  return true;
}

}  // namespace

void launch_w4a4_fused_gu_silu_nvfp4(const void* a_fp4, const void* a_sf_swz,
                                     const void* w_gu_fp4, const void* w_gu_sf_swz,
                                     void* q_out_fp4, void* s_out_swz,
                                     std::uint32_t M, std::uint32_t I, std::uint32_t K,
                                     float alpha_gate, float alpha_up, float inv_g_down,
                                     void* stream) {
  if (M == 0u || I == 0u || K == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const unsigned int num_m_tiles = (M + 127u) / 128u;
  const unsigned int num_n_tiles = I / 64u;

  if (M > 128u) {
    const bool stream_out =
        (static_cast<std::size_t>(M) * (I >> 1)) > (18ull * 1024ull * 1024ull);
    const bool use_ws17_256 = ((I & 127u) == 0u) && (std::getenv("SPARKSCORE_NO_WS17_GU") == nullptr);
    if (use_ws17_256) {
      static std::once_flag ws17_attr_once;
      std::call_once(ws17_attr_once, []() {
        cudaFuncSetAttribute(w4a4_ws17_fused_gu_silu_nvfp4_128x256_s3_kernel<true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kSmemWs17Gu256S3));
        cudaFuncSetAttribute(w4a4_ws17_fused_gu_silu_nvfp4_128x256_s3_kernel<false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kSmemWs17Gu256S3));
      });
      CUtensorMap amap{}, bmap{};
      if (get_tma_map(a_fp4, M, K >> 1, 128u, amap) &&
          get_tma_map(w_gu_fp4, 2u * I, K >> 1, 128u, bmap)) {
        const unsigned int num_n256 = I / 128u;
        if (stream_out) {
          pdl_launch((w4a4_ws17_fused_gu_silu_nvfp4_128x256_s3_kernel<true>),
                     dim3(num_m_tiles * num_n256), dim3(544u), kSmemWs17Gu256S3, s, amap, bmap,
                     static_cast<const unsigned char*>(a_sf_swz),
                     static_cast<const unsigned char*>(w_gu_sf_swz),
                     static_cast<unsigned char*>(q_out_fp4), static_cast<unsigned char*>(s_out_swz),
                     M, I, K, alpha_gate, alpha_up, inv_g_down, num_m_tiles);
        } else {
          pdl_launch((w4a4_ws17_fused_gu_silu_nvfp4_128x256_s3_kernel<false>),
                     dim3(num_m_tiles * num_n256), dim3(544u), kSmemWs17Gu256S3, s, amap, bmap,
                     static_cast<const unsigned char*>(a_sf_swz),
                     static_cast<const unsigned char*>(w_gu_sf_swz),
                     static_cast<unsigned char*>(q_out_fp4), static_cast<unsigned char*>(s_out_swz),
                     M, I, K, alpha_gate, alpha_up, inv_g_down, num_m_tiles);
        }
        return;
      }
    }
    CUtensorMap amap{}, bmap{};
    if (get_tma_map(a_fp4, M, K >> 1, 128u, amap) &&
        get_tma_map(w_gu_fp4, 2u * I, K >> 1, 64u, bmap)) {
      if (stream_out) {
        pdl_launch((w4a4_tma_fused_gu_silu_nvfp4_128x128_s2_kernel<true>),
                   dim3(num_m_tiles * num_n_tiles), dim3(256u), kSmemTmaGuS2, s, amap, bmap,
                   static_cast<const unsigned char*>(a_sf_swz),
                   static_cast<const unsigned char*>(w_gu_sf_swz),
                   static_cast<unsigned char*>(q_out_fp4), static_cast<unsigned char*>(s_out_swz),
                   M, I, K, alpha_gate, alpha_up, inv_g_down, num_m_tiles);
      } else {
        pdl_launch((w4a4_tma_fused_gu_silu_nvfp4_128x128_s2_kernel<false>),
                   dim3(num_m_tiles * num_n_tiles), dim3(256u), kSmemTmaGuS2, s, amap, bmap,
                   static_cast<const unsigned char*>(a_sf_swz),
                   static_cast<const unsigned char*>(w_gu_sf_swz),
                   static_cast<unsigned char*>(q_out_fp4), static_cast<unsigned char*>(s_out_swz),
                   M, I, K, alpha_gate, alpha_up, inv_g_down, num_m_tiles);
      }
      return;
    }
  }

  pdl_launch(w4a4_ca_fused_gu_silu_nvfp4_128x128_s2_kernel, dim3(num_m_tiles * num_n_tiles),
             dim3(256u), kSmemCaS2, s, static_cast<const unsigned char*>(a_fp4),
             static_cast<const unsigned char*>(a_sf_swz),
             static_cast<const unsigned char*>(w_gu_fp4),
             static_cast<const unsigned char*>(w_gu_sf_swz),
             static_cast<unsigned char*>(q_out_fp4), static_cast<unsigned char*>(s_out_swz),
             M, I, K, alpha_gate, alpha_up, inv_g_down, num_m_tiles);
}

void launch_w4a4_ws_smallm_bf16(const void* a_fp4, const void* a_sf_swz,
                                const void* w_fp4, const void* w_sf_swz,
                                void* y_bf16, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                                float alpha, float beta, void* stream) {
  if (M == 0u || N == 0u || K == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const unsigned int num_m_tiles = (M + 127u) / 128u;
  const unsigned int num_n_tiles = N / 128u;
  const bool has_beta = (beta != 0.0f);

  if (M > 128u) {
    CUtensorMap amap{}, bmap{};
    if (get_tma_map(a_fp4, M, K >> 1, 128u, amap) &&
        get_tma_map(w_fp4, N, K >> 1, 128u, bmap)) {
      // Keep A resident in GB10 24 MB L2 when A exceeds 14 MB (e.g. mlp_dn K=14336..17408 at large M)
      const std::size_t a_bytes = static_cast<std::size_t>(M) * K * 9u / 16u;
      const unsigned int group_m = (a_bytes > 14ull * 1024ull * 1024ull) ? 12u : 0u;
      const bool stream_out =
          (static_cast<std::size_t>(M) * N * 2ull) > (18ull * 1024ull * 1024ull);
      if (has_beta) {
        pdl_launch((w4a4_tma_gemm_bf16_128x128_s2_kernel<true, false>),
                   dim3(num_m_tiles * num_n_tiles), dim3(256u), kSmemTmaBf16S2, s, amap, bmap,
                   static_cast<const unsigned char*>(a_sf_swz),
                   static_cast<const unsigned char*>(w_sf_swz),
                   static_cast<__nv_bfloat16*>(y_bf16), M, N, K, alpha, num_m_tiles, num_n_tiles,
                   group_m);
      } else if (stream_out) {
        pdl_launch((w4a4_tma_gemm_bf16_128x128_s2_kernel<false, true>),
                   dim3(num_m_tiles * num_n_tiles), dim3(256u), kSmemTmaBf16S2, s, amap, bmap,
                   static_cast<const unsigned char*>(a_sf_swz),
                   static_cast<const unsigned char*>(w_sf_swz),
                   static_cast<__nv_bfloat16*>(y_bf16), M, N, K, alpha, num_m_tiles, num_n_tiles,
                   group_m);
      } else {
        pdl_launch((w4a4_tma_gemm_bf16_128x128_s2_kernel<false, false>),
                   dim3(num_m_tiles * num_n_tiles), dim3(256u), kSmemTmaBf16S2, s, amap, bmap,
                   static_cast<const unsigned char*>(a_sf_swz),
                   static_cast<const unsigned char*>(w_sf_swz),
                   static_cast<__nv_bfloat16*>(y_bf16), M, N, K, alpha, num_m_tiles, num_n_tiles,
                   group_m);
      }
      return;
    }
  }

  if (has_beta) {
    pdl_launch((w4a4_ca_gemm_bf16_128x128_s2_kernel<true>), dim3(num_m_tiles * num_n_tiles),
               dim3(256u), kSmemCaS2, s, static_cast<const unsigned char*>(a_fp4),
               static_cast<const unsigned char*>(a_sf_swz),
               static_cast<const unsigned char*>(w_fp4),
               static_cast<const unsigned char*>(w_sf_swz), static_cast<__nv_bfloat16*>(y_bf16),
               M, N, K, alpha, num_m_tiles);
  } else {
    pdl_launch((w4a4_ca_gemm_bf16_128x128_s2_kernel<false>), dim3(num_m_tiles * num_n_tiles),
               dim3(256u), kSmemCaS2, s, static_cast<const unsigned char*>(a_fp4),
               static_cast<const unsigned char*>(a_sf_swz),
               static_cast<const unsigned char*>(w_fp4),
               static_cast<const unsigned char*>(w_sf_swz), static_cast<__nv_bfloat16*>(y_bf16),
               M, N, K, alpha, num_m_tiles);
  }
}

}  // namespace glitter::sparkscore
