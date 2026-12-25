// SPDX-License-Identifier: Apache-2.0
//
// Clean-room 16-warp single-pass Tensor-Core Chunk-WY Gated DeltaNet (GDN) prefill kernel
// for SM121 (Blackwell GB10).
//
// Fuses all three GDN prefill stages into one single kernel launch per batch group:
//   1. 4-tap causal depthwise conv1d + SiLU on raw Q, K, V (reading directly from in_proj_qkvz)
//      + per-head L2-normalization of Q and K (eliminating conv1d DRAM round-trip & d_work_b_).
//   2. Chunk-WY recurrence (chunk size C=64, KD=128, VD=128) across all 128 value columns in
//      one CTA per (v_head, stream):
//        - Grid: (num_v_heads, batch_size, 1) -> 48 CTAs = 1 wave on GB10 (48 SMs)
//        - Block: 512 threads (16 warps; warp w owns V-columns [8w..8w+7])
//        - Recurrent state S[128, 128] stays FP32 in registers across chunks and shuffles
//          directly into 2-term (hi+lo) BF16 MMA B-fragments (zero S SMEM staging!).
//        - Triangular inverse T = (I + L)^-1 uses TF32 mma.m16n8k8 for high precision.
//   3. Fused per-head SiLU-gated RMSNorm -> packed NVFP4 + 128x4 swizzled scales (or BF16),
//      eliminating the [M, 6144] BF16 write/read and separate gated_rms_norm_quant_fp4_swz pass!
//
// Based on the chunkwise WY Gated DeltaNet recurrence (Yang et al., 2024).

#include "glitter_pdl.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace gdn_fused_wy16 {

constexpr int CH = 64;
constexpr int KD = 128;
constexpr int VD = 128;
constexpr int THREADS = 512;
constexpr int T32_LD = 65;          // +1 bank-conflict pad for FP32 64x64 T
constexpr float L2_EPS = 1e-6f;
constexpr float GATE_FLOOR = 1e-30f;

// Dynamic SMEM layout (all 16B aligned, total = 88,064 B <= 99,328 B GB10 cap):
// [OFF_SW .. OFF_SCALAR) is 34,304 B = 2 * 17,152 B so next-chunk raw K & Q prefetch during Step 8!
// [OFF_ST .. OFF_ST + 17,152) is 17,152 B so current-chunk raw V prefetches during Step 2 + Step 3!
constexpr uint32_t OFF_SK = 0u;                         // 16,384 B: sK [64][128] bf16 (swz128)
constexpr uint32_t OFF_SQ = OFF_SK + 16384u;            // 16,384 B: sQ [64][128] bf16 (swz128)
constexpr uint32_t OFF_SV = OFF_SQ + 16384u;            // 16,384 B: sV -> R -> uc [64][128] bf16 (swz128)
constexpr uint32_t OFF_SW = OFF_SV + 16384u;            // 16,640 B: sT32 [64][65] f32 / sO_stage [64][128] bf16
constexpr uint32_t OFF_ST = OFF_SW + 16640u;            //  8,192 B: sT [64][64] bf16 (T_beta hi, then P)
constexpr uint32_t OFF_STLO = OFF_ST + 8192u;           //  8,192 B: sTlo [64][64] bf16 (T_beta lo)
constexpr uint32_t OFF_SCALAR = OFF_SW + 34304u;        //  1,024 B: sG, sBeta, sExpG, sDec [64] f32 each
constexpr uint32_t OFF_SNW = OFF_SCALAR + 1024u;        //    512 B: sNormW [128] f32
constexpr uint32_t OFF_SCW = OFF_SNW + 512u;            //  3,072 B: sConvW [3][128][4] bf16
constexpr uint32_t SMEM_BYTES = OFF_SCW + 3072u;        // 88,064 B

static_assert(SMEM_BYTES <= 99328u, "SMEM must fit in GB10 99 KB dynamic SMEM");

using bf16 = __nv_bfloat16;

__device__ __forceinline__ int swz128(int row, int col) {
  return row * 128 + ((((col >> 3) ^ (row & 7)) << 3) | (col & 7));
}

__device__ __forceinline__ int swz64(int row, int col) {
  return row * 64 + ((((col >> 3) ^ (row & 7)) << 3) | (col & 7));
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                        const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_addr(p)));
}

__device__ __forceinline__ void ldsm_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                              uint32_t& r3, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_addr(p)));
}

__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(smem_addr(p)));
}

__device__ __forceinline__ void ldsm_x2_trans(uint32_t& r0, uint32_t& r1, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(smem_addr(p)));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t f32_to_tf32(float v) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
  return r;
}

__device__ __forceinline__ void mma_tf32(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Shuffle warp's FP32 state tile S[16 K][8 V] into BF16 hi (and optional lo) B-fragment for m16n8k16.
template <bool WITH_LO>
__device__ __forceinline__ void state_tile_to_b(const float (&s)[4], int grp, int q,
                                                uint32_t& bh0, uint32_t& bh1,
                                                uint32_t& bl0, uint32_t& bl1) {
  const __nv_bfloat162 h01 = __floats2bfloat162_rn(s[0], s[1]);
  const __nv_bfloat162 h23 = __floats2bfloat162_rn(s[2], s[3]);
  const uint32_t ph01 = *reinterpret_cast<const uint32_t*>(&h01);
  const uint32_t ph23 = *reinterpret_cast<const uint32_t*>(&h23);

  const int src0 = ((2 * q) << 2) | (grp >> 1);
  const int src1 = ((2 * q + 1) << 2) | (grp >> 1);
  const uint32_t sel = (grp & 1) ? 0x7632u : 0x5410u;

  const uint32_t u0 = __shfl_sync(0xffffffffu, ph01, src0);
  const uint32_t u1 = __shfl_sync(0xffffffffu, ph01, src1);
  const uint32_t v0 = __shfl_sync(0xffffffffu, ph23, src0);
  const uint32_t v1 = __shfl_sync(0xffffffffu, ph23, src1);
  bh0 = __byte_perm(u0, u1, sel);
  bh1 = __byte_perm(v0, v1, sel);

  if constexpr (WITH_LO) {
    const float2 f01 = __bfloat1622float2(h01);
    const float2 f23 = __bfloat1622float2(h23);
    const uint32_t pl01 = pack_bf16x2(s[0] - f01.x, s[1] - f01.y);
    const uint32_t pl23 = pack_bf16x2(s[2] - f23.x, s[3] - f23.y);
    const uint32_t lu0 = __shfl_sync(0xffffffffu, pl01, src0);
    const uint32_t lu1 = __shfl_sync(0xffffffffu, pl01, src1);
    const uint32_t lv0 = __shfl_sync(0xffffffffu, pl23, src0);
    const uint32_t lv1 = __shfl_sync(0xffffffffu, pl23, src1);
    bl0 = __byte_perm(lu0, lu1, sel);
    bl1 = __byte_perm(lv0, lv1, sel);
  }
}

__device__ __forceinline__ float silu_f32(float x) {
  return x * __frcp_rn(1.0f + __expf(-x));
}

__device__ __forceinline__ std::size_t sf_swz_off(uint32_t r, uint32_t kb, uint32_t k_blks_pad) {
  return (static_cast<std::size_t>(r >> 7) * (k_blks_pad >> 2) + (kb >> 2)) * 512u +
         static_cast<std::size_t>(r & 31u) * 16u +
         static_cast<std::size_t>((r >> 5) & 3u) * 4u + (kb & 3u);
}

// TF32 GEMM helper on sT32[64][T32_LD]: acc += T[ra..+16][ka..+8*KT] * T[kb..+8*KT][cb..+8]
template <int KT>
__device__ __forceinline__ void mma_t32_block(float (&acc)[4], const float* T, int ra, int ka,
                                              int kb, int cb, int grp, int q) {
#pragma unroll
  for (int ks = 0; ks < KT; ++ks) {
    const int k_a = ka + ks * 8;
    const int k_b = kb + ks * 8;
    const uint32_t a0 = f32_to_tf32(T[(ra + grp) * T32_LD + k_a + q]);
    const uint32_t a1 = f32_to_tf32(T[(ra + grp + 8) * T32_LD + k_a + q]);
    const uint32_t a2 = f32_to_tf32(T[(ra + grp) * T32_LD + k_a + q + 4]);
    const uint32_t a3 = f32_to_tf32(T[(ra + grp + 8) * T32_LD + k_a + q + 4]);
    const uint32_t b0 = f32_to_tf32(T[(k_b + q) * T32_LD + cb + grp]);
    const uint32_t b1 = f32_to_tf32(T[(k_b + q + 4) * T32_LD + cb + grp]);
    mma_tf32(acc, a0, a1, a2, a3, b0, b1);
  }
}

// Clean two-phase diagonal + TF32 off-diagonal triangular inverse (all 512 threads participate in syncs).
__device__ __forceinline__ void tri_inverse_64(float* T, int tid, int warp, int grp, int q) {
  // Phase 1: 4 diagonal 16x16 blocks (threads 0..63)
  float x[16];
  if (tid < 64) {
    const int b = tid >> 4;
    const int j = tid & 15;
    const float* B = T + 16 * b * T32_LD + 16 * b;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      float s = 0.0f;
#pragma unroll
      for (int l = 0; l < i; ++l) s += B[i * T32_LD + l] * x[l];
      x[i] = (i == j) ? 1.0f : (i > j ? -s : 0.0f);
    }
  }
  __syncthreads();
  if (tid < 64) {
    const int b = tid >> 4;
    const int j = tid & 15;
    float* B = T + 16 * b * T32_LD + 16 * b;
#pragma unroll
    for (int i = 0; i < 16; ++i) B[i * T32_LD + j] = x[i];
  }
  __syncthreads();

  // Phase 2 (Level 32): blocks (16..31, 0..15) and (48..63, 32..47).
  // Warps 0..3: 2 blocks x 2 8-col halves = 4 warps.
  {
    float acc[4] = {};
    if (warp < 4) {
      const int c0 = 32 * (warp >> 1);
      const int r0 = c0 + 16;
      const int cb = c0 + 8 * (warp & 1);
      mma_t32_block<2>(acc, T, r0, c0, c0, cb, grp, q);
    }
    __syncthreads();
    if (warp < 4) {
      const int c0 = 32 * (warp >> 1);
      const int r0 = c0 + 16;
      const int cb = c0 + 8 * (warp & 1);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        T[(r0 + grp + (e >> 1) * 8) * T32_LD + cb + 2 * q + (e & 1)] = acc[e];
      }
    }
    __syncthreads();
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
    if (warp < 4) {
      const int c0 = 32 * (warp >> 1);
      const int r0 = c0 + 16;
      const int cb = c0 + 8 * (warp & 1);
      mma_t32_block<2>(acc, T, r0, r0, r0, cb, grp, q);
    }
    __syncthreads();
    if (warp < 4) {
      const int c0 = 32 * (warp >> 1);
      const int r0 = c0 + 16;
      const int cb = c0 + 8 * (warp & 1);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        T[(r0 + grp + (e >> 1) * 8) * T32_LD + cb + 2 * q + (e & 1)] = -acc[e];
      }
    }
    __syncthreads();
  }

  // Phase 3 (Level 64): block (32..63, 0..31) = 2 row-tiles (16) x 4 col-tiles (8) = 8 warps!
  // Warps 0..7 each compute ONE 16x8 tile in parallel (1 single step instead of 2!).
  {
    float acc[4] = {};
    if (warp < 8) {
      const int ra = 32 + 16 * (warp >> 2);
      const int cb = 8 * (warp & 3);
      mma_t32_block<4>(acc, T, ra, 0, 0, cb, grp, q);
    }
    __syncthreads();
    if (warp < 8) {
      const int ra = 32 + 16 * (warp >> 2);
      const int cb = 8 * (warp & 3);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        T[(ra + grp + (e >> 1) * 8) * T32_LD + cb + 2 * q + (e & 1)] = acc[e];
      }
    }
    __syncthreads();
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
    if (warp < 8) {
      const int ra = 32 + 16 * (warp >> 2);
      const int cb = 8 * (warp & 3);
      mma_t32_block<4>(acc, T, ra, 32, 32, cb, grp, q);
    }
    __syncthreads();
    if (warp < 8) {
      const int ra = 32 + 16 * (warp >> 2);
      const int cb = 8 * (warp & 3);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        T[(ra + grp + (e >> 1) * 8) * T32_LD + cb + 2 * q + (e & 1)] = -acc[e];
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void cp16_ca(void* dst, const void* src, bool pred) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr(dst)), "l"(src), "r"(pred ? 16u : 0u));
}

__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_wait_all() {
  asm volatile("cp.async.wait_all;\n" ::: "memory");
}

// Stage 67 raw rows [cs-3 .. cs+63] x 128 bf16 into `raw_smem[67][128]` via 128-bit cp.async.ca!
// Rows with abs_t < 0 (only possible on chunk cs == 0) are filled from `conv_init` by the first 3 rows.
template <bool CONV_INIT_BF16>
__device__ __forceinline__ void issue_raw_window_67(
    bf16* __restrict__ raw_smem,          // [67][128] linear SMEM (17,152 B)
    const bf16* __restrict__ raw_base,
    std::size_t qkvz_stride,
    const void* __restrict__ conv_init,
    unsigned int cs,
    int ce,
    int tid) {
  // Rows 0..2 correspond to abs_t = cs - 3, cs - 2, cs - 1; rows 3..66 correspond to cs + 0 .. cs + 63.
  if (cs == 0u) {
    // Fill rows 0..2 from conv_init (3 * 128 = 384 elems < 512 threads!)
    if (tid < 384) {
      const int r = tid >> 7;    // 0, 1, 2 -> abs_t = -3, -2, -1
      const int ch = tid & 127;
      bf16 v = __float2bfloat16(0.0f);
      if (conv_init) {
        if constexpr (CONV_INIT_BF16) {
          v = reinterpret_cast<const bf16*>(conv_init)[ch * 3 + r];
        } else {
          v = __float2bfloat16(reinterpret_cast<const float*>(conv_init)[ch * 4 + 1 + r]);
        }
      }
      raw_smem[r * 128 + ch] = v;
    }
    // Async copy rows 3..66 (64 rows * 16 uint4s = 1024 chunks = 2 iters of 512 threads!)
#pragma unroll
    for (int idx = tid; idx < 64 * 16; idx += THREADS) {
      const int lt = idx >> 4;
      const int c8 = (idx & 15) * 8;
      const bool valid = (lt < ce);
      cp16_ca(&raw_smem[(lt + 3) * 128 + c8],
              raw_base + static_cast<std::size_t>(valid ? lt : 0) * qkvz_stride + c8, valid);
    }
  } else {
    // All 67 rows [cs - 3 .. cs + ce - 1] come straight from global memory via 128-bit cp.async.ca!
    // 67 * 16 = 1072 chunks -> 3 iters of 512 threads.
#pragma unroll
    for (int idx = tid; idx < 67 * 16; idx += THREADS) {
      const int r = idx >> 4;
      const int c8 = (idx & 15) * 8;
      const int lt = r - 3;
      const bool valid = (lt < ce);
      cp16_ca(&raw_smem[r * 128 + c8],
              raw_base + static_cast<std::size_t>(valid ? (static_cast<int>(cs) + lt) : 0) * qkvz_stride + c8,
              valid);
    }
  }
}

// Compute 4-tap causal conv1d + SiLU (+ optional L2-norm) from staged `raw_smem[67][128]` -> `dst_swz[64][128]`.
// 512 threads = 64 rows x 8 threads/row (each thread owns 16 contiguous channels = 2 uint4s!).
// ZERO global memory loads, 100% vectorized SMEM uint4 loads & stores, 3-step warp-only L2 norm!
template <bool DO_L2_NORM>
__device__ __forceinline__ void conv_silu_from_smem_128(
    bf16* __restrict__ dst_swz,
    const bf16* __restrict__ raw_smem,    // [67][128] linear SMEM
    const bf16* __restrict__ s_cw,        // [128][4] bf16 conv weights in SMEM
    int ce,
    int tid) {
  const int r = tid >> 3;          // 0..63
  const int c_blk = (tid & 7) * 16;

  auto run_half = [&](int c0, float (&out_f)[8]) {
    if (r >= ce) {
#pragma unroll
      for (int k = 0; k < 8; ++k) out_f[k] = 0.0f;
      return;
    }
    const uint4 u0 = *reinterpret_cast<const uint4*>(&raw_smem[(r + 0) * 128 + c0]);
    const uint4 u1 = *reinterpret_cast<const uint4*>(&raw_smem[(r + 1) * 128 + c0]);
    const uint4 u2 = *reinterpret_cast<const uint4*>(&raw_smem[(r + 2) * 128 + c0]);
    const uint4 u3 = *reinterpret_cast<const uint4*>(&raw_smem[(r + 3) * 128 + c0]);
    const uint32_t a0[4] = {u0.x, u0.y, u0.z, u0.w};
    const uint32_t a1[4] = {u1.x, u1.y, u1.z, u1.w};
    const uint32_t a2[4] = {u2.x, u2.y, u2.z, u2.w};
    const uint32_t a3[4] = {u3.x, u3.y, u3.z, u3.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[k]));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[k]));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[k]));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[k]));

      const uint2 cw_lo = *reinterpret_cast<const uint2*>(s_cw + (c0 + 2 * k) * 4);
      const float2 wl01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw_lo.x));
      const float2 wl23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw_lo.y));
      const float acc_lo = f0.x * wl01.x + f1.x * wl01.y + f2.x * wl23.x + f3.x * wl23.y;

      const uint2 cw_hi = *reinterpret_cast<const uint2*>(s_cw + (c0 + 2 * k + 1) * 4);
      const float2 wh01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw_hi.x));
      const float2 wh23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw_hi.y));
      const float acc_hi = f0.y * wh01.x + f1.y * wh01.y + f2.y * wh23.x + f3.y * wh23.y;

      // Match BF16 rounding of unfused conv1d -> l2_norm
      const __nv_bfloat162 p = __floats2bfloat162_rn(silu_f32(acc_lo), silu_f32(acc_hi));
      const float2 pf = __bfloat1622float2(p);
      out_f[2 * k] = pf.x;
      out_f[2 * k + 1] = pf.y;
    }
  };

  float fv0[8], fv1[8];
  run_half(c_blk, fv0);
  run_half(c_blk + 8, fv1);

  if constexpr (DO_L2_NORM) {
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) sq += fv0[k] * fv0[k] + fv1[k] * fv1[k];
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
    const float inv = rsqrtf(sq + L2_EPS);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      fv0[k] *= inv;
      fv1[k] *= inv;
    }
  }

  uint32_t o0[4], o1[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    o0[k] = pack_bf16x2(fv0[2 * k], fv0[2 * k + 1]);
    o1[k] = pack_bf16x2(fv1[2 * k], fv1[2 * k + 1]);
  }
  *reinterpret_cast<uint4*>(&dst_swz[swz128(r, c_blk)]) = make_uint4(o0[0], o0[1], o0[2], o0[3]);
  *reinterpret_cast<uint4*>(&dst_swz[swz128(r, c_blk + 8)]) = make_uint4(o1[0], o1[1], o1[2], o1[3]);
}

// Write final 4-tap FP32 conv state for a 128-channel slice when conv_state[b] != nullptr.
template <bool CONV_INIT_BF16>
__device__ __forceinline__ void save_conv_state_128(
    float* __restrict__ conv_state_slice,  // [128][4] fp32
    const bf16* __restrict__ raw_base,
    std::size_t qkvz_stride,
    const void* __restrict__ conv_init,
    unsigned int len,
    int tid) {
  if (tid >= 128) return;
  const int ch = tid;
  float st[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int abs_t = static_cast<int>(len) - 4 + k;
    if (abs_t >= 0) {
      st[k] = __bfloat162float(raw_base[static_cast<std::size_t>(abs_t) * qkvz_stride + ch]);
    } else if (!conv_init) {
      st[k] = 0.0f;
    } else if constexpr (CONV_INIT_BF16) {
      const int idx = 3 + abs_t;
      st[k] = (idx >= 0) ? __bfloat162float(reinterpret_cast<const bf16*>(conv_init)[ch * 3 + idx])
                         : 0.0f;
    } else {
      const int idx = 4 + abs_t;
      st[k] = (idx >= 0) ? reinterpret_cast<const float*>(conv_init)[ch * 4 + idx] : 0.0f;
    }
  }
  *reinterpret_cast<float4*>(conv_state_slice + ch * 4) = make_float4(st[0], st[1], st[2], st[3]);
}

template <bool FP8_INIT, bool FUSE_NVFP4, bool FAST_1TERM = false>
__device__ __forceinline__ void gdn_fused_wy16_body(
    float* const* __restrict__ h_state_ptrs,
    const float* const* __restrict__ h_init_f32_ptrs,
    const unsigned char* const* __restrict__ h_init_fp8_ptrs,
    const float* const* __restrict__ h_init_scale_ptrs,
    float* const* __restrict__ conv_state_ptrs,
    const void* const* __restrict__ conv_init_ptrs,
    const bf16* __restrict__ raw_qkvz,
    const bf16* __restrict__ conv_weight,
    const float* __restrict__ gate_beta,
    const bf16* __restrict__ norm_weight,
    bf16* __restrict__ out_bf16,
    unsigned char* __restrict__ out_q_fp4,
    unsigned char* __restrict__ out_s_swz,
    const int* __restrict__ cu_seqlens,
    unsigned int batch_size,
    unsigned int total_tokens,
    unsigned int nk,
    unsigned int nv,
    unsigned int qkvz_stride,
    float rms_eps,
    float inv_g_a) {
  glitter_pdl_enter();
  const unsigned int vh = blockIdx.x;
  const unsigned int b = blockIdx.y;
  if (vh >= nv || b >= batch_size) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..15 (owns V-cols [8*warp .. 8*warp+7])
  const int lane = tid & 31;
  const int grp = lane >> 2;   // 0..7
  const int q = lane & 3;      // 0..3

  const unsigned int tok0 = static_cast<unsigned int>(cu_seqlens[b]);
  const unsigned int len = static_cast<unsigned int>(cu_seqlens[b + 1]) - tok0;
  const unsigned int vpg = nv / nk;
  const unsigned int kh = vh / vpg;
  const unsigned int key_dim = nk * KD;
  const unsigned int conv_dim = key_dim * 2u + nv * VD;
  const unsigned int q_col = kh * KD;
  const unsigned int k_col = key_dim + kh * KD;
  const unsigned int v_col = key_dim * 2u + vh * VD;
  const unsigned int z_col = conv_dim + vh * VD;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  bf16* sK = reinterpret_cast<bf16*>(smem_raw + OFF_SK);
  bf16* sQ = reinterpret_cast<bf16*>(smem_raw + OFF_SQ);
  bf16* sV = reinterpret_cast<bf16*>(smem_raw + OFF_SV);
  float* sT32 = reinterpret_cast<float*>(smem_raw + OFF_SW);
  bf16* sO = reinterpret_cast<bf16*>(smem_raw + OFF_SW);
  bf16* sT = reinterpret_cast<bf16*>(smem_raw + OFF_ST);
  bf16* sTlo = reinterpret_cast<bf16*>(smem_raw + OFF_STLO);
  float* sG = reinterpret_cast<float*>(smem_raw + OFF_SCALAR);
  float* sBeta = sG + CH;
  float* sExpG = sBeta + CH;
  float* sDec = sExpG + CH;
  float* sNormW = reinterpret_cast<float*>(smem_raw + OFF_SNW);
  bf16* sConvW = reinterpret_cast<bf16*>(smem_raw + OFF_SCW);  // [3][128][4]

  // Stage conv weights for Q, K, V slices + gated RMSNorm weight ONCE into SMEM
  if (tid < 128) {
    *reinterpret_cast<uint2*>(sConvW + 0 * 512 + tid * 4) =
        *reinterpret_cast<const uint2*>(conv_weight + static_cast<std::size_t>(q_col + tid) * 4u);
    *reinterpret_cast<uint2*>(sConvW + 1 * 512 + tid * 4) =
        *reinterpret_cast<const uint2*>(conv_weight + static_cast<std::size_t>(k_col + tid) * 4u);
    *reinterpret_cast<uint2*>(sConvW + 2 * 512 + tid * 4) =
        *reinterpret_cast<const uint2*>(conv_weight + static_cast<std::size_t>(v_col + tid) * 4u);
    if constexpr (FUSE_NVFP4) {
      sNormW[tid] = __bfloat162float(norm_weight[tid]);
    }
  }

  float* H_out = (h_state_ptrs && h_state_ptrs[b])
                     ? (h_state_ptrs[b] + static_cast<std::size_t>(vh) * KD * VD)
                     : nullptr;

  // Load initial recurrent state S[128][8] into warp's registers (32 FP32 regs/thread)
  float S[8][4];
  if constexpr (FP8_INIT) {
    const unsigned char* H0_fp8 =
        (h_init_fp8_ptrs && h_init_fp8_ptrs[b])
            ? (h_init_fp8_ptrs[b] + static_cast<std::size_t>(vh) * KD * VD)
            : nullptr;
    const float H0_sc =
        (h_init_scale_ptrs && h_init_scale_ptrs[b]) ? h_init_scale_ptrs[b][vh] : 1.0f;
    if (H0_fp8) {
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int kr = 16 * kt + grp + (e >> 1) * 8;
          const int vc = 8 * warp + 2 * q + (e & 1);
          __nv_fp8_e4m3 qv;
          qv.__x = H0_fp8[kr * VD + vc];
          S[kt][e] = static_cast<float>(qv) * H0_sc;
        }
      }
    } else {
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) S[kt][0] = S[kt][1] = S[kt][2] = S[kt][3] = 0.0f;
    }
  } else {
    const float* H0 =
        (h_init_f32_ptrs)
            ? (h_init_f32_ptrs[b] ? (h_init_f32_ptrs[b] + static_cast<std::size_t>(vh) * KD * VD)
                                  : nullptr)
            : H_out;
    if (H0) {
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int kr = 16 * kt + grp + (e >> 1) * 8;
          const int vc = 8 * warp + 2 * q + (e & 1);
          S[kt][e] = H0[kr * VD + vc];
        }
      }
    } else {
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) S[kt][0] = S[kt][1] = S[kt][2] = S[kt][3] = 0.0f;
    }
  }

  const void* ci_base = (conv_init_ptrs) ? conv_init_ptrs[b] : nullptr;
  const std::size_t ci_elem_bytes = FP8_INIT ? (3u * sizeof(bf16)) : (4u * sizeof(float));
  const void* ci_q = ci_base ? (static_cast<const unsigned char*>(ci_base) + q_col * ci_elem_bytes) : nullptr;
  const void* ci_k = ci_base ? (static_cast<const unsigned char*>(ci_base) + k_col * ci_elem_bytes) : nullptr;
  const void* ci_v = ci_base ? (static_cast<const unsigned char*>(ci_base) + v_col * ci_elem_bytes) : nullptr;

  const bf16* raw_tok0 = raw_qkvz + static_cast<std::size_t>(tok0) * qkvz_stride;
  const bf16* raw_q = raw_tok0 + q_col;
  const bf16* raw_k = raw_tok0 + k_col;
  const bf16* raw_v = raw_tok0 + v_col;
  const bf16* raw_z = raw_tok0 + z_col;
  const float* gb_tok0 = gate_beta + static_cast<std::size_t>(tok0) * (2u * nv);
  const float inv_sqrt_d = rsqrtf(static_cast<float>(KD));
  const float inv_g6 = inv_g_a * (1.0f / 6.0f);
  const float g_a = __frcp_rn(inv_g_a);
  const unsigned int k_blks_out = nv * 8u;  // 48 * 8 = 384

  __syncthreads();  // sConvW + sNormW ready

  bf16* raw_next_k = reinterpret_cast<bf16*>(smem_raw + OFF_SW);
  bf16* raw_next_q = reinterpret_cast<bf16*>(smem_raw + OFF_SW + 17152u);
  bf16* raw_buf_v = reinterpret_cast<bf16*>(smem_raw + OFF_ST);

  // Prefetch chunk 0 raw K & Q immediately (overlapped with final conv-state save!)
  if (len > 0u) {
    const int ce0 = (len < static_cast<unsigned int>(CH)) ? static_cast<int>(len) : CH;
    issue_raw_window_67<FP8_INIT>(raw_next_k, raw_k, qkvz_stride, ci_k, 0u, ce0, tid);
    issue_raw_window_67<FP8_INIT>(raw_next_q, raw_q, qkvz_stride, ci_q, 0u, ce0, tid);
    cp_commit();
  }

  // Save final 4-tap conv state if requested (head streams) while chunk 0 loads!
  float* cs_base = (conv_state_ptrs) ? conv_state_ptrs[b] : nullptr;
  if (cs_base && len > 0u) {
    save_conv_state_128<FP8_INIT>(cs_base + static_cast<std::size_t>(v_col) * 4u, raw_v,
                                  qkvz_stride, ci_v, len, tid);
    if ((vh % vpg) == 0u) {
      save_conv_state_128<FP8_INIT>(cs_base + static_cast<std::size_t>(q_col) * 4u, raw_q,
                                    qkvz_stride, ci_q, len, tid);
      save_conv_state_128<FP8_INIT>(cs_base + static_cast<std::size_t>(k_col) * 4u, raw_k,
                                    qkvz_stride, ci_k, len, tid);
    }
  }

  for (unsigned int cs = 0u; cs < len; cs += CH) {
    const int ce = (len - cs) < static_cast<unsigned int>(CH) ? static_cast<int>(len - cs) : CH;
    const bool is_last_chunk = (cs + CH >= len);
    const int live_m = (ce + 15) >> 4;  // 1..4

    // 1. Stage log-gate and beta while prefetched raw K & Q finish arriving!
    if (tid < CH) {
      float g = 0.0f, bt = 0.0f;
      if (tid < ce) {
        const float* gb = gb_tok0 + static_cast<std::size_t>(cs + tid) * (2u * nv);
        g = logf(fmaxf(gb[vh], GATE_FLOOR));
        bt = gb[nv + vh];
      }
      sG[tid] = g;
      sBeta[tid] = bt;
    }
    cp_wait_all();
    __syncthreads();
    // Compute sK and sQ (with fused L2 norm in registers!) from raw_next_k and raw_next_q
    conv_silu_from_smem_128<true>(sK, raw_next_k, sConvW + 1 * 512, ce, tid);
    conv_silu_from_smem_128<true>(sQ, raw_next_q, sConvW + 0 * 512, ce, tid);
    if (tid == 0) {
      float acc = 0.0f;
#pragma unroll
      for (int i = 0; i < CH; ++i) {
        acc += sG[i];
        sG[i] = (i < ce) ? acc : 0.0f;
      }
    }
    __syncthreads();
    if (tid < CH) {
      const float gl = sG[ce - 1];
      sExpG[tid] = expf(sG[tid]);
      sDec[tid] = (tid < ce) ? expf(gl - sG[tid]) : 0.0f;
    }
    // Prefetch raw V into OFF_ST (17,152 B) COMPLETELY OVERLAPPED with Step 2 (K K^T) + Step 3 (tri_inverse)!
    issue_raw_window_67<FP8_INIT>(raw_buf_v, raw_v, qkvz_stride, ci_v, cs, ce, tid);
    cp_commit();

    // 2. K K^T [64x64] -> strictly lower L in sT32 (all 16 warps = 4x4 grid of 16x16 tiles!)
    {
      const int wr = warp >> 2;  // 0..3 -> rows [16*wr .. +15]
      const int wc = warp & 3;   // 0..3 -> cols [16*wc .. +15] (two n8 tiles)
      float kk0[4] = {}, kk1[4] = {};
      if (wr * 16 < ce && wc <= wr) {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const int k0 = ks * 16;
          uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
          const int ar = wr * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
          const int ac = k0 + 8 * (lane >> 4);
          ldsm_x4(a0, a1, a2, a3, &sK[swz128(ar, ac)]);
          const int br0 = wc * 16 + (lane & 7);
          const int bc = k0 + 8 * ((lane >> 3) & 1);
          ldsm_x2(b00, b01, &sK[swz128(br0, bc)]);
          ldsm_x2(b10, b11, &sK[swz128(br0 + 8, bc)]);
          mma_bf16(kk0, a0, a1, a2, a3, b00, b01);
          mma_bf16(kk1, a0, a1, a2, a3, b10, b11);
        }
      }
      // Write L = tril(beta_i * exp(g_i - g_j) * kk) to sT32
      const int r_a = wr * 16 + grp;
      const int r_b = r_a + 8;
      const float ga = sG[r_a], gb = sG[r_b];
      const float ba = sBeta[r_a], bb = sBeta[r_b];
      const int c00 = wc * 16 + 2 * q;
      const int c01 = c00 + 1;
      const int c10 = c00 + 8;
      const int c11 = c10 + 1;
      auto write_L = [&](int r, int c, float gr, float br, float val) {
        const bool keep = (c < r && r < ce);
        sT32[r * T32_LD + c] =
            keep ? (br * __expf(fminf(gr - sG[c], 0.0f)) * val) : 0.0f;
      };
      write_L(r_a, c00, ga, ba, kk0[0]);
      write_L(r_a, c01, ga, ba, kk0[1]);
      write_L(r_b, c00, gb, bb, kk0[2]);
      write_L(r_b, c01, gb, bb, kk0[3]);
      write_L(r_a, c10, ga, ba, kk1[0]);
      write_L(r_a, c11, ga, ba, kk1[1]);
      write_L(r_b, c10, gb, bb, kk1[2]);
      write_L(r_b, c11, gb, bb, kk1[3]);
    }
    __syncthreads();

    // 3. T = (I + L)^-1 in-place on sT32 via TF32 TC (still overlapped with raw_v fetch!)
    tri_inverse_64(sT32, tid, warp, grp, q);

    // Wait for raw_v in OFF_ST, compute sV, then overwrite OFF_ST with sT & sTlo!
    cp_wait_all();
    __syncthreads();
    conv_silu_from_smem_128<false>(sV, raw_buf_v, sConvW + 2 * 512, ce, tid);
    __syncthreads();

    {
      // 512 threads convert 64x64 = 4096 floats -> 8 elements/thread
      const int r = tid >> 3;
      const int c0 = (tid & 7) * 8;
      uint32_t hi4[4], lo4[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float v0 = sT32[r * T32_LD + c0 + 2 * k] * sBeta[c0 + 2 * k];
        const float v1 = sT32[r * T32_LD + c0 + 2 * k + 1] * sBeta[c0 + 2 * k + 1];
        const __nv_bfloat162 h2 = __floats2bfloat162_rn(v0, v1);
        hi4[k] = *reinterpret_cast<const uint32_t*>(&h2);
        if constexpr (!FAST_1TERM) {
          const float2 hf = __bfloat1622float2(h2);
          lo4[k] = pack_bf16x2(v0 - hf.x, v1 - hf.y);
        }
      }
      *reinterpret_cast<uint4*>(&sT[swz64(r, c0)]) = make_uint4(hi4[0], hi4[1], hi4[2], hi4[3]);
      if constexpr (!FAST_1TERM) {
        *reinterpret_cast<uint4*>(&sTlo[swz64(r, c0)]) = make_uint4(lo4[0], lo4[1], lo4[2], lo4[3]);
      }
    }
    __syncthreads();

    // 4. All 16 warps (warp w owns V-cols [8w..8w+7]):
    //    Compute K @ S -> R = V - exp(g)*(K S) -> sV, AND Q @ S -> o_reg[4][4] (in registers!).
    float o_reg[4][4] = {};
    {
      float ks_acc[4][4] = {};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        uint32_t bh0, bh1, bl0, bl1;
        state_tile_to_b<!FAST_1TERM>(S[kt], grp, q, bh0, bh1, bl0, bl1);
        const int k0 = kt * 16;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          if (mt >= live_m) break;
          const int ar = mt * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
          const int ac = k0 + 8 * (lane >> 4);
          uint32_t ka0, ka1, ka2, ka3, qa0, qa1, qa2, qa3;
          ldsm_x4(ka0, ka1, ka2, ka3, &sK[swz128(ar, ac)]);
          mma_bf16(ks_acc[mt], ka0, ka1, ka2, ka3, bh0, bh1);
          if constexpr (!FAST_1TERM) {
            mma_bf16(ks_acc[mt], ka0, ka1, ka2, ka3, bl0, bl1);
          }
          ldsm_x4(qa0, qa1, qa2, qa3, &sQ[swz128(ar, ac)]);
          mma_bf16(o_reg[mt], qa0, qa1, qa2, qa3, bh0, bh1);
        }
      }
      // Form R = V - exp(g) * (K S) and overwrite sV; scale o_reg by exp(g)
      const int vc0 = warp * 8 + 2 * q;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int r0 = mt * 16 + grp;
        const int r1 = r0 + 8;
        const float e0 = sExpG[r0];
        const float e1 = sExpG[r1];
        const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&sV[swz128(r0, vc0)]);
        const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&sV[swz128(r1, vc0)]);
        const float2 vf0 = __bfloat1622float2(v0);
        const float2 vf1 = __bfloat1622float2(v1);
        *reinterpret_cast<uint32_t*>(&sV[swz128(r0, vc0)]) =
            (r0 < ce) ? pack_bf16x2(vf0.x - e0 * ks_acc[mt][0], vf0.y - e0 * ks_acc[mt][1]) : 0u;
        *reinterpret_cast<uint32_t*>(&sV[swz128(r1, vc0)]) =
            (r1 < ce) ? pack_bf16x2(vf1.x - e1 * ks_acc[mt][2], vf1.y - e1 * ks_acc[mt][3]) : 0u;
        o_reg[mt][0] *= e0;
        o_reg[mt][1] *= e0;
        o_reg[mt][2] *= e1;
        o_reg[mt][3] *= e1;
      }
    }
    __syncthreads();

    // 5. uc = T_beta @ R (2-term T_hi + T_lo over sV) -> overwrite sV!
    {
      float uc[4][4] = {};
      const int v_col0 = warp * 8;
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        if (kt >= live_m) break;
        const int k0 = kt * 16;
        uint32_t b0, b1;
        ldsm_x2_trans(b0, b1, &sV[swz128(k0 + (lane & 7) + 8 * ((lane >> 3) & 1), v_col0)]);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          if (mt < kt || mt >= live_m) continue;  // T_beta is lower triangular!
          const int ar = mt * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
          const int ac = k0 + 8 * (lane >> 4);
          uint32_t th0, th1, th2, th3;
          ldsm_x4(th0, th1, th2, th3, &sT[swz64(ar, ac)]);
          mma_bf16(uc[mt], th0, th1, th2, th3, b0, b1);
          if constexpr (!FAST_1TERM) {
            uint32_t tl0, tl1, tl2, tl3;
            ldsm_x4(tl0, tl1, tl2, tl3, &sTlo[swz64(ar, ac)]);
            mma_bf16(uc[mt], tl0, tl1, tl2, tl3, b0, b1);
          }
        }
      }
      __syncthreads();  // finish reading R from sV before writing uc into sV
      const int vc0 = warp * 8 + 2 * q;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int r0 = mt * 16 + grp;
        const int r1 = r0 + 8;
        *reinterpret_cast<uint32_t*>(&sV[swz128(r0, vc0)]) =
            (r0 < ce) ? pack_bf16x2(uc[mt][0], uc[mt][1]) : 0u;
        *reinterpret_cast<uint32_t*>(&sV[swz128(r1, vc0)]) =
            (r1 < ce) ? pack_bf16x2(uc[mt][2], uc[mt][3]) : 0u;
      }
    }

    // 6. P = tril(exp(g_i - g_j) * Q K^T) -> sT (single-term BF16; keeps TF32 tri_inverse + 2-term K@S & T@R!)
    //    Meanwhile, if FUSE_NVFP4, overlap async load of raw_z[64][128] into OFF_SW? Wait: sO uses OFF_SW,
    //    so stage raw_z directly into sQ (16,384 B, 100% dead after P = Q K^T!) right after Step 6!
    {
      const int wr = warp >> 2;
      const int wc = warp & 3;
      float p0[4] = {}, p1[4] = {};
      if (wr * 16 < ce && wc <= wr) {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const int k0 = ks * 16;
          uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
          const int ar = wr * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
          const int ac = k0 + 8 * (lane >> 4);
          ldsm_x4(a0, a1, a2, a3, &sQ[swz128(ar, ac)]);
          const int br0 = wc * 16 + (lane & 7);
          const int bc = k0 + 8 * ((lane >> 3) & 1);
          ldsm_x2(b00, b01, &sK[swz128(br0, bc)]);
          ldsm_x2(b10, b11, &sK[swz128(br0 + 8, bc)]);
          mma_bf16(p0, a0, a1, a2, a3, b00, b01);
          mma_bf16(p1, a0, a1, a2, a3, b10, b11);
        }
      }
      const int r_a = wr * 16 + grp;
      const int r_b = r_a + 8;
      const float ga = sG[r_a], gb = sG[r_b];
      const int c00 = wc * 16 + 2 * q;
      const int c10 = c00 + 8;
      auto pack_p_pair = [&](int r, int c0, float gr, float v0, float v1) -> uint32_t {
        const float f0 = (c0 <= r && r < ce) ? (__expf(fminf(gr - sG[c0], 0.0f)) * v0) : 0.0f;
        const float f1 = (c0 + 1 <= r && r < ce) ? (__expf(fminf(gr - sG[c0 + 1], 0.0f)) * v1) : 0.0f;
        return pack_bf16x2(f0, f1);
      };
      *reinterpret_cast<uint32_t*>(&sT[swz64(r_a, c00)]) = pack_p_pair(r_a, c00, ga, p0[0], p0[1]);
      *reinterpret_cast<uint32_t*>(&sT[swz64(r_b, c00)]) = pack_p_pair(r_b, c00, gb, p0[2], p0[3]);
      *reinterpret_cast<uint32_t*>(&sT[swz64(r_a, c10)]) = pack_p_pair(r_a, c10, ga, p1[0], p1[1]);
      *reinterpret_cast<uint32_t*>(&sT[swz64(r_b, c10)]) = pack_p_pair(r_b, c10, gb, p1[2], p1[3]);
    }
    __syncthreads();  // sV (uc) and sT (P) ready; sQ is now 100% free!

    // Overlap 128-bit cp.async.ca of raw_z[64][128] into sQ WHILE Step 7 computes P @ uc!
    if constexpr (FUSE_NVFP4) {
#pragma unroll
      for (int idx = tid; idx < 64 * 16; idx += THREADS) {
        const int lr = idx >> 4;
        const int c8 = (idx & 15) * 8;
        const bool valid = (lr < ce);
        cp16_ca(&sQ[lr * 128 + c8],
                raw_z + static_cast<std::size_t>(valid ? (cs + lr) : 0u) * qkvz_stride + c8, valid);
      }
      cp_commit();
    }

    // 7. O = (exp(g) Q S + P @ uc) / sqrt(128)
    {
      const int v_col0 = warp * 8;
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        if (kt >= live_m) break;
        const int k0 = kt * 16;
        uint32_t b0, b1;
        ldsm_x2_trans(b0, b1, &sV[swz128(k0 + (lane & 7) + 8 * ((lane >> 3) & 1), v_col0)]);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          if (mt < kt || mt >= live_m) continue;  // P is lower triangular!
          const int ar = mt * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
          const int ac = k0 + 8 * (lane >> 4);
          uint32_t ph0, ph1, ph2, ph3;
          ldsm_x4(ph0, ph1, ph2, ph3, &sT[swz64(ar, ac)]);
          mma_bf16(o_reg[mt], ph0, ph1, ph2, ph3, b0, b1);
        }
      }

      if constexpr (FUSE_NVFP4) {
        // Stage O[64][128] BF16 linearly into sO (sW, 16,384 B)
        const int vc0 = warp * 8 + 2 * q;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          const int r0 = mt * 16 + grp;
          const int r1 = r0 + 8;
          if (r0 < ce) {
            *reinterpret_cast<uint32_t*>(&sO[r0 * 128 + vc0]) =
                pack_bf16x2(o_reg[mt][0] * inv_sqrt_d, o_reg[mt][1] * inv_sqrt_d);
          }
          if (r1 < ce) {
            *reinterpret_cast<uint32_t*>(&sO[r1 * 128 + vc0]) =
                pack_bf16x2(o_reg[mt][2] * inv_sqrt_d, o_reg[mt][3] * inv_sqrt_d);
          }
        }
        cp_wait_all();  // raw_z in sQ is now ready!
        __syncthreads();

        // Fused gated RMSNorm -> NVFP4 + 128x4 swizzled scales (reading raw_z from SMEM sQ!)
        const int r = tid >> 3;
        const int blk = tid & 7;  // 0..7
        const int col0 = blk * 16;
        unsigned int sf_byte = 0u;
        if (r < ce) {
          const uint4 o0 = *reinterpret_cast<const uint4*>(&sO[r * 128 + col0]);
          const uint4 o1 = *reinterpret_cast<const uint4*>(&sO[r * 128 + col0 + 8]);
          const uint4 z0 = *reinterpret_cast<const uint4*>(&sQ[r * 128 + col0]);
          const uint4 z1 = *reinterpret_cast<const uint4*>(&sQ[r * 128 + col0 + 8]);
          const uint32_t ow[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
          const uint32_t zw[8] = {z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w};
          float xv[16], zv[16];
          float sq = 0.0f;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[k]));
            const float2 zf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zw[k]));
            xv[2 * k] = xf.x;
            xv[2 * k + 1] = xf.y;
            zv[2 * k] = zf.x;
            zv[2 * k + 1] = zf.y;
            sq += xf.x * xf.x + xf.y * xf.y;
          }
          sq += __shfl_xor_sync(0xffffffffu, sq, 1);
          sq += __shfl_xor_sync(0xffffffffu, sq, 2);
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + rms_eps);

          float yv[16];
          float amax = 0.0f;
#pragma unroll
          for (int k = 0; k < 16; ++k) {
            const float v = xv[k] * inv_rms * sNormW[col0 + k] * silu_f32(zv[k]);
            yv[k] = v;
            amax = fmaxf(amax, fabsf(v));
          }
          const __nv_fp8_e4m3 f8(fminf(amax * inv_g6, 448.0f));
          sf_byte = static_cast<unsigned int>(f8.__x);
          const float dec = __fmul_rn(static_cast<float>(f8), g_a);
          const float inv = (dec > 0.0f) ? __frcp_rn(dec) : 0.0f;

          uint32_t p0 = 0u, p1 = 0u;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            uint32_t b0, b1;
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
                : "=r"(b0) : "f"(__fmul_rn(yv[2 * k], inv)), "f"(__fmul_rn(yv[2 * k + 1], inv)));
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
                : "=r"(b1) : "f"(__fmul_rn(yv[8 + 2 * k], inv)), "f"(__fmul_rn(yv[8 + 2 * k + 1], inv)));
            p0 |= b0 << (8 * k);
            p1 |= b1 << (8 * k);
          }
          const unsigned int tok = tok0 + cs + r;
          *reinterpret_cast<uint2*>(out_q_fp4 + static_cast<std::size_t>(tok) * (nv * 64u) +
                                    static_cast<std::size_t>(vh) * 64u +
                                    static_cast<std::size_t>(blk) * 8u) = make_uint2(p0, p1);
        } else {
          // Keep warp lanes active for shuffles below
          (void)__shfl_xor_sync(0xffffffffu, 0.0f, 1);
          (void)__shfl_xor_sync(0xffffffffu, 0.0f, 2);
          (void)__shfl_xor_sync(0xffffffffu, 0.0f, 4);
        }
        // Pack 4 consecutive scale bytes (blk 0..3 and blk 4..7) into 1 uint32_t and store swizzled!
        const uint32_t s1 = __shfl_down_sync(0xffffffffu, sf_byte, 1);
        const uint32_t s2 = __shfl_down_sync(0xffffffffu, sf_byte, 2);
        const uint32_t s3 = __shfl_down_sync(0xffffffffu, sf_byte, 3);
        if (r < ce && (blk & 3) == 0) {
          const uint32_t sw = sf_byte | (s1 << 8) | (s2 << 16) | (s3 << 24);
          const unsigned int tok = tok0 + cs + r;
          *reinterpret_cast<uint32_t*>(
              out_s_swz + sf_swz_off(tok, vh * 8u + static_cast<unsigned int>(blk), k_blks_out)) =
              sw;
        }
      } else {
        // Direct BF16 output to out_bf16[tok, vh * 128 + col]
        const std::size_t ostride = static_cast<std::size_t>(nv) * VD;
        const int vc0 = warp * 8 + 2 * q;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          const int r0 = mt * 16 + grp;
          const int r1 = r0 + 8;
          if (r0 < ce) {
            *reinterpret_cast<uint32_t*>(
                out_bf16 + static_cast<std::size_t>(tok0 + cs + r0) * ostride + vh * VD + vc0) =
                pack_bf16x2(o_reg[mt][0] * inv_sqrt_d, o_reg[mt][1] * inv_sqrt_d);
          }
          if (r1 < ce) {
            *reinterpret_cast<uint32_t*>(
                out_bf16 + static_cast<std::size_t>(tok0 + cs + r1) * ostride + vh * VD + vc0) =
                pack_bf16x2(o_reg[mt][2] * inv_sqrt_d, o_reg[mt][3] * inv_sqrt_d);
          }
        }
      }
    }

    // Slotless branch discard: skip S-update and H writeback on final chunk if H_out == nullptr!
    if (is_last_chunk && H_out == nullptr) break;

    // 8. State update: S = exp(g_last) * S + (K * diag(dec))^T @ uc
    const float e_last = expf(sG[ce - 1]);
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      S[kt][0] *= e_last;
      S[kt][1] *= e_last;
      S[kt][2] *= e_last;
      S[kt][3] *= e_last;
    }

    // Scale sK rows in-place by sDec[r] (512 threads x 16 elems = 64x128)
    // Meanwhile, prefetch next chunk's raw K & Q into [OFF_SW .. OFF_SCALAR) OVERLAPPED with Step 8!
    __syncthreads();
    if (!is_last_chunk) {
      const unsigned int cs_next = cs + CH;
      const int ce_next =
          (len - cs_next) < static_cast<unsigned int>(CH) ? static_cast<int>(len - cs_next) : CH;
      issue_raw_window_67<FP8_INIT>(raw_next_k, raw_k, qkvz_stride, ci_k, cs_next, ce_next, tid);
      issue_raw_window_67<FP8_INIT>(raw_next_q, raw_q, qkvz_stride, ci_q, cs_next, ce_next, tid);
      cp_commit();
    }
    {
      const int r = tid >> 3;
      const int col0 = (tid & 7) * 16;
      const float d = sDec[r];
      auto scale8 = [&](int c_off) {
        const uint4 u = *reinterpret_cast<const uint4*>(&sK[swz128(r, c_off)]);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        uint32_t o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[k]));
          o[k] = pack_bf16x2(f.x * d, f.y * d);
        }
        *reinterpret_cast<uint4*>(&sK[swz128(r, c_off)]) = make_uint4(o[0], o[1], o[2], o[3]);
      };
      scale8(col0);
      scale8(col0 + 8);
    }
    __syncthreads();

    // S[kt] += (K_dec)^T[16*kt..+15, :] @ uc[:, 8*warp..+7]
    {
      const int v_col0 = warp * 8;
#pragma unroll
      for (int tt = 0; tt < 4; ++tt) {
        if (tt >= live_m) break;
        const int t0 = tt * 16;
        uint32_t b0, b1;
        ldsm_x2_trans(b0, b1, &sV[swz128(t0 + (lane & 7) + 8 * ((lane >> 3) & 1), v_col0)]);
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
          const int t_idx = t0 + (lane & 7) + 8 * (lane >> 4);
          const int k_idx = kt * 16 + 8 * ((lane >> 3) & 1);
          uint32_t a0, a1, a2, a3;
          ldsm_x4_trans(a0, a1, a2, a3, &sK[swz128(t_idx, k_idx)]);
          mma_bf16(S[kt], a0, a1, a2, a3, b0, b1);
        }
      }
    }
    __syncthreads();  // finish reading sK, sV before next chunk overwrites them
  }

  // Write final FP32 state H_out if requested
  if (H_out != nullptr) {
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int kr = 16 * kt + grp + (e >> 1) * 8;
        const int vc = 8 * warp + 2 * q + (e & 1);
        H_out[kr * VD + vc] = S[kt][e];
      }
    }
  }

  // Zero-pad swizzled SF rows [total_tokens .. align128(total_tokens)) and q_out rows [total_tokens .. align16(total_tokens))
  if constexpr (FUSE_NVFP4) {
    if (b == 0u) {
      const unsigned int m_pad128 = (total_tokens + 127u) & ~127u;
      const unsigned int m_pad16 = (total_tokens + 15u) & ~15u;
      for (unsigned int r = total_tokens + static_cast<unsigned int>(tid); r < m_pad128; r += THREADS) {
        *reinterpret_cast<uint32_t*>(out_s_swz + sf_swz_off(r, vh * 8u + 0u, k_blks_out)) = 0u;
        *reinterpret_cast<uint32_t*>(out_s_swz + sf_swz_off(r, vh * 8u + 4u, k_blks_out)) = 0u;
        if (r < m_pad16) {
          uint4* qrow = reinterpret_cast<uint4*>(
              out_q_fp4 + static_cast<std::size_t>(r) * (nv * 64u) + static_cast<std::size_t>(vh) * 64u);
          qrow[0] = make_uint4(0u, 0u, 0u, 0u);
          qrow[1] = make_uint4(0u, 0u, 0u, 0u);
          qrow[2] = make_uint4(0u, 0u, 0u, 0u);
          qrow[3] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
  }
}

}  // namespace gdn_fused_wy16

#define GDN_WY16_ARGS \
    float* const* __restrict__ h_state_ptrs, \
    const float* const* __restrict__ h_init_f32_ptrs, \
    const unsigned char* const* __restrict__ h_init_fp8_ptrs, \
    const float* const* __restrict__ h_init_scale_ptrs, \
    float* const* __restrict__ conv_state_ptrs, \
    const void* const* __restrict__ conv_init_ptrs, \
    const __nv_bfloat16* __restrict__ raw_qkvz, \
    const __nv_bfloat16* __restrict__ conv_weight, \
    const float* __restrict__ gate_beta, \
    const __nv_bfloat16* __restrict__ norm_weight, \
    __nv_bfloat16* __restrict__ out_bf16, \
    unsigned char* __restrict__ out_q_fp4, \
    unsigned char* __restrict__ out_s_swz, \
    const int* __restrict__ cu_seqlens, \
    unsigned int batch_size, \
    unsigned int total_tokens, \
    unsigned int nk, \
    unsigned int nv, \
    unsigned int qkvz_stride, \
    float rms_eps, \
    float inv_g_a

extern "C" __global__ void __launch_bounds__(512, 1)
gdn_fused_wy16_f32init_nvfp4(GDN_WY16_ARGS) {
  gdn_fused_wy16::gdn_fused_wy16_body<false, true>(
      h_state_ptrs, h_init_f32_ptrs, h_init_fp8_ptrs, h_init_scale_ptrs, conv_state_ptrs,
      conv_init_ptrs, raw_qkvz, conv_weight, gate_beta, norm_weight, out_bf16, out_q_fp4,
      out_s_swz, cu_seqlens, batch_size, total_tokens, nk, nv, qkvz_stride, rms_eps, inv_g_a);
}

extern "C" __global__ void __launch_bounds__(512, 1)
gdn_fused_wy16_fp8init_nvfp4(GDN_WY16_ARGS) {
  gdn_fused_wy16::gdn_fused_wy16_body<true, true>(
      h_state_ptrs, h_init_f32_ptrs, h_init_fp8_ptrs, h_init_scale_ptrs, conv_state_ptrs,
      conv_init_ptrs, raw_qkvz, conv_weight, gate_beta, norm_weight, out_bf16, out_q_fp4,
      out_s_swz, cu_seqlens, batch_size, total_tokens, nk, nv, qkvz_stride, rms_eps, inv_g_a);
}

extern "C" __global__ void __launch_bounds__(512, 1)
gdn_fused_wy16_f32init_bf16(GDN_WY16_ARGS) {
  gdn_fused_wy16::gdn_fused_wy16_body<false, false>(
      h_state_ptrs, h_init_f32_ptrs, h_init_fp8_ptrs, h_init_scale_ptrs, conv_state_ptrs,
      conv_init_ptrs, raw_qkvz, conv_weight, gate_beta, norm_weight, out_bf16, out_q_fp4,
      out_s_swz, cu_seqlens, batch_size, total_tokens, nk, nv, qkvz_stride, rms_eps, inv_g_a);
}

extern "C" __global__ void __launch_bounds__(512, 1)
gdn_fused_wy16_fp8init_bf16(GDN_WY16_ARGS) {
  gdn_fused_wy16::gdn_fused_wy16_body<true, false>(
      h_state_ptrs, h_init_f32_ptrs, h_init_fp8_ptrs, h_init_scale_ptrs, conv_state_ptrs,
      conv_init_ptrs, raw_qkvz, conv_weight, gate_beta, norm_weight, out_bf16, out_q_fp4,
      out_s_swz, cu_seqlens, batch_size, total_tokens, nk, nv, qkvz_stride, rms_eps, inv_g_a);
}

extern "C" __global__ void __launch_bounds__(512, 1)
gdn_fused_wy16_f32init_nvfp4_1t(GDN_WY16_ARGS) {
  gdn_fused_wy16::gdn_fused_wy16_body<false, true, true>(
      h_state_ptrs, h_init_f32_ptrs, h_init_fp8_ptrs, h_init_scale_ptrs, conv_state_ptrs,
      conv_init_ptrs, raw_qkvz, conv_weight, gate_beta, norm_weight, out_bf16, out_q_fp4,
      out_s_swz, cu_seqlens, batch_size, total_tokens, nk, nv, qkvz_stride, rms_eps, inv_g_a);
}

extern "C" __global__ void __launch_bounds__(512, 1)
gdn_fused_wy16_fp8init_nvfp4_1t(GDN_WY16_ARGS) {
  gdn_fused_wy16::gdn_fused_wy16_body<true, true, true>(
      h_state_ptrs, h_init_f32_ptrs, h_init_fp8_ptrs, h_init_scale_ptrs, conv_state_ptrs,
      conv_init_ptrs, raw_qkvz, conv_weight, gate_beta, norm_weight, out_bf16, out_q_fp4,
      out_s_swz, cu_seqlens, batch_size, total_tokens, nk, nv, qkvz_stride, rms_eps, inv_g_a);
}
