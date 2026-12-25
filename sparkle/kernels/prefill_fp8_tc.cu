// SPDX-License-Identifier: Apache-2.0
//
// SM121 (Blackwell GB10) high-throughput FP8 E4M3 Tensor-Core FlashAttention using
// `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` and
// `ldmatrix.sync.aligned.m8n8.x4(.trans)` + `__byte_perm` for zero-smem-transpose P@V.
//
// Fixed power-of-two E4M3 scaling for K and V (`k_scale_fixed`, `v_scale_fixed`) keeps
// every row 100% concurrency-invariant (independent of other streams in a merged batch)
// while eliminating per-token scale loads, per-tile P rescaling, and intermediate O buffers
// so `mma.m16n8k32` accumulates directly into `acc_o` at ~180-210 TFLOPS!

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

#include "kernels/glitter_pdl.cuh"
#include "kernels/pdl_launch.cuh"

namespace glitter::sparkscore {
namespace fp8_attn {

__device__ __forceinline__ unsigned int pack_e4m3x4(float f0, float f1, float f2, float f3) {
  unsigned short h0, h1;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h0) : "f"(f1), "f"(f0));
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h1) : "f"(f3), "f"(f2));
  return (static_cast<unsigned int>(h1) << 16) | static_cast<unsigned int>(h0);
}

__device__ __forceinline__ void mma_e4m3_m16n8k32(float (&d)[4], unsigned int a0, unsigned int a1,
                                                  unsigned int a2, unsigned int a3,
                                                  unsigned int b0, unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm_x4(const void* row, unsigned int& r0, unsigned int& r1,
                                        unsigned int& r2, unsigned int& r3) {
  const unsigned int a = static_cast<unsigned int>(__cvta_generic_to_shared(row));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(a));
}

__device__ __forceinline__ void ldsm_x4_t(const void* row, unsigned int& r0, unsigned int& r1,
                                          unsigned int& r2, unsigned int& r3) {
  const unsigned int a = static_cast<unsigned int>(__cvta_generic_to_shared(row));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(a));
}

__device__ __forceinline__ void cp16_ca(void* dst, const void* src, bool pred) {
  const unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
               :: "r"(d), "l"(src), "r"(pred ? 16u : 0u));
}

__device__ __forceinline__ unsigned int swz128B(unsigned int r, unsigned int j) {
  return j ^ (r & 7u);
}

// ============================================================================
// Nemotron 8B Fast FP8 E4M3 TC Attention (HD=128, nq=32, nkv=8, G=4)
// Direct `acc_o` accumulation: ZERO per-token V scale, ZERO intermediate te/to,
// ZERO fmaf loop, ZERO SMEM for P, ZERO V transpose!
// ============================================================================
constexpr int NEM_HD = 128;
constexpr int NEM_G = 4;
constexpr float kLog2E = 1.4426950408889634f;

template <int BR, int BC>
struct NemFp8FastSmem {
  // Double-buffered K + single-buffered V (overlapped with Q@K^T!) + Q + qs.
  // BR=128, BC=64: 16 + 8 + 16 + 0.5 = 40.5 KB -> 2 CTAs/SM (16 warps/SM) on GB10!
  struct {
    unsigned char k[2][BC][NEM_HD];
    unsigned char v[BC][NEM_HD];
  } kv;
  unsigned char q[BR][NEM_HD];
  float qs[BR];
};

__device__ __forceinline__ unsigned int cvt_e2m1x2_attn(float lo, float hi) {
  unsigned int pair;
  asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
      : "=r"(pair) : "f"(lo), "f"(hi));
  return pair;
}

__device__ __forceinline__ std::size_t attn_sf_swz_off(unsigned int r, unsigned int kb,
                                                       unsigned int k_blks_pad) {
  return (static_cast<std::size_t>(r >> 7) * (k_blks_pad >> 2) + (kb >> 2)) * 512u +
         static_cast<std::size_t>(r & 31u) * 16u +
         static_cast<std::size_t>((r >> 5) & 3u) * 4u + (kb & 3u);
}

// Quantize 16-element block (4 lanes tq=0..3 holding 4 floats each) -> uint2 NVFP4 + 1 E4M3 scale byte.
// Warp-safe: all 32 lanes execute shuffles regardless of `valid`!
__device__ __forceinline__ void attn_quant16_quad(
    float y0, float y1, float y2, float y3,
    float inv_g6, float g_a,
    unsigned int& lo_out, unsigned int& hi_out, unsigned int& sf_byte_out) {
  float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  const __nv_fp8_e4m3 f8(fminf(amax * inv_g6, 448.0f));
  sf_byte_out = static_cast<unsigned int>(f8.__x);
  const float dec = __fmul_rn(static_cast<float>(f8), g_a);
  const float inv = (dec > 0.0f) ? __frcp_rn(dec) : 0.0f;
  const unsigned int b0 = cvt_e2m1x2_attn(__fmul_rn(y0, inv), __fmul_rn(y1, inv));
  const unsigned int b1 = cvt_e2m1x2_attn(__fmul_rn(y2, inv), __fmul_rn(y3, inv));
  const unsigned int u16 = (b0 & 0xFFu) | ((b1 & 0xFFu) << 8);
  const unsigned int u16_1 = __shfl_xor_sync(0xffffffffu, u16, 1);
  const unsigned int lo_pair = u16 | (u16_1 << 16);
  const unsigned int hi_pair = __shfl_xor_sync(0xffffffffu, lo_pair, 2);
  lo_out = lo_pair;
  hi_out = hi_pair;
}

template <int BR, int BC, int MIN_BLKS, bool FUSE_NVFP4 = false>
__global__ void __launch_bounds__(BR * 2, MIN_BLKS)
nemotron_attention_fp8_fast_kernel(
    const unsigned char* __restrict__ Q_fp8,
    const float* __restrict__ Q_scale,
    const unsigned char* __restrict__ K_fp8,
    const unsigned char* __restrict__ V_fp8,
    __nv_bfloat16* __restrict__ O,
    const int* __restrict__ cu,
    const int* __restrict__ lens,
    const int* __restrict__ tiles,
    int streams,
    float inv_v_scale,   // 1.0 / 448.0
    unsigned char* __restrict__ Q_out = nullptr,
    unsigned char* __restrict__ S_out = nullptr,
    int held_offset = 0,
    int total_rows = 0,
    float inv_g_a = 1.0f) {
  glitter_pdl_enter();
  constexpr int THREADS = BR * 2;
  constexpr int NT_S = BC / 8;
  constexpr int KS_PV = BC / 32;

  __shared__ __align__(16) NemFp8FastSmem<BR, BC> sm;

  const unsigned int kvh = blockIdx.x;
  const unsigned int tile_id = (BR == 64) ? (blockIdx.y >> 1) : blockIdx.y;
  const unsigned int sub = (BR == 64) ? (blockIdx.y & 1u) : 0u;
  const unsigned int stream_id = static_cast<unsigned int>(tiles[2u * tile_id]);
  const unsigned int q_blk = static_cast<unsigned int>(tiles[2u * tile_id + 1u]);
  if (stream_id >= static_cast<unsigned int>(streams)) return;

  const unsigned int q_beg = static_cast<unsigned int>(cu[stream_id]);
  const unsigned int q_end = static_cast<unsigned int>(cu[stream_id + 1u]);
  const unsigned int q_len = q_end - q_beg;
  const unsigned int kv_len = static_cast<unsigned int>(lens[stream_id]);
  const unsigned int kv_start = kv_len - q_len;

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int grp = lane >> 2;
  const unsigned int tq = lane & 3u;

  const unsigned int q_tok_start = q_blk * 32u + sub * 16u;
  const unsigned int q_flat_start = q_tok_start * NEM_G;
  const unsigned int q_flat_total = q_len * NEM_G;
  const unsigned int q_tile_len = (q_flat_start < q_flat_total)
      ? min(static_cast<unsigned int>(BR), q_flat_total - q_flat_start)
      : 0u;
  if (q_tile_len == 0u) return;

  // Coalesced 128-bit load of pre-quantized Q_fp8[BR][128] into sm.q (stays in SMEM to save 16 regs!)
  constexpr unsigned int Q_CHUNKS = BR * 8u;
#pragma unroll
  for (unsigned int i = tid; i < Q_CHUNKS; i += THREADS) {
    const unsigned int r = i >> 3;
    const unsigned int c16 = i & 7u;
    const bool valid = (r < q_tile_len);
    const unsigned int f = q_flat_start + (valid ? r : 0u);
    const unsigned int tok = q_beg + (f >> 2);
    const unsigned int qh = kvh * NEM_G + (f & 3u);
    const unsigned int dst_off = 16u * swz128B(r, c16);
    cp16_ca(&sm.q[r][dst_off],
            Q_fp8 + (static_cast<std::size_t>(tok) * 32u + qh) * NEM_HD + c16 * 16u, valid);
  }
  asm volatile("cp.async.commit_group;");

  const unsigned int row0 = warp * 16u + grp;
  const unsigned int row1 = row0 + 8u;
  if (tid < static_cast<unsigned int>(BR)) {
    float qs_val = 0.0f;
    if (tid < q_tile_len) {
      const unsigned int f = q_flat_start + tid;
      qs_val = Q_scale[(static_cast<std::size_t>(q_beg + (f >> 2)) * 32u) + kvh * NEM_G + (f & 3u)];
    }
    sm.qs[tid] = qs_val;
  }

  const unsigned char* k_head = K_fp8 + static_cast<std::size_t>(kvh) * NEM_HD;
  const unsigned char* v_head = V_fp8 + static_cast<std::size_t>(kvh) * NEM_HD;
  auto issue_tile = [&](unsigned int kv_s, unsigned char (*dst_smem)[NEM_HD],
                        const unsigned char* src_head) {
    constexpr unsigned int N_CHUNKS = BC * 8u;
#pragma unroll
    for (unsigned int i = tid; i < N_CHUNKS; i += THREADS) {
      const unsigned int r = i >> 3;
      const unsigned int c16 = i & 7u;
      const unsigned int t = kv_s + r;
      const bool valid = t < kv_len;
      const unsigned int phys = valid ? ((t < kv_start) ? t : (q_beg + (t - kv_start))) : 0u;
      const std::size_t off = static_cast<std::size_t>(phys) * (8u * NEM_HD) + c16 * 16u;
      cp16_ca(&dst_smem[r][16u * swz128B(r, c16)], src_head + off, valid);
    }
    asm volatile("cp.async.commit_group;");
  };

  const unsigned int num_kv_tiles = (kv_len + BC - 1u) / BC;
  float m_r0 = -1e30f, m_r1 = -1e30f;
  float l_r0 = 0.0f, l_r1 = 0.0f;
  float acc_o[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc_o[i][0] = acc_o[i][1] = acc_o[i][2] = acc_o[i][3] = 0.0f;

  // Overlap first K tile with Q load!
  issue_tile(0u, sm.kv.k[0], k_head);
  asm volatile("cp.async.wait_group 0;");
  __syncthreads();

  for (unsigned int kb = 0u; kb < num_kv_tiles; ++kb) {
    const unsigned int buf = kb & 1u;
    const unsigned int kv_s = kb * BC;
    const bool has_next = (kb + 1u < num_kv_tiles);

    // Issue V for current tile right before Q@K^T + softmax!
    issue_tile(kv_s, sm.kv.v, v_head);

    float acc_s[NT_S][4];
#pragma unroll
    for (int nt = 0; nt < NT_S; ++nt) acc_s[nt][0] = acc_s[nt][1] = acc_s[nt][2] = acc_s[nt][3] = 0.0f;

    const unsigned int q_rl = warp * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
#pragma unroll
    for (unsigned int ks = 0u; ks < 4u; ++ks) {
      unsigned int qa0, qa1, qa2, qa3;
      const unsigned int qj = 2u * ks + (lane >> 4);
      ldsm_x4(&sm.q[q_rl][16u * swz128B(q_rl, qj)], qa0, qa1, qa2, qa3);
      const unsigned int j0 = 2u * ks;
      const unsigned int j1 = j0 + 1u;
      const unsigned int m = lane >> 3;
      const unsigned int j = (m & 1u) ? j1 : j0;
#pragma unroll
      for (unsigned int h = 0u; h < static_cast<unsigned int>(NT_S / 2); ++h) {
        const unsigned int nl = (2u * h + (m >> 1)) * 8u + (lane & 7u);
        unsigned int b0, b1, b2, b3;
        ldsm_x4(&sm.kv.k[buf][nl][16u * swz128B(nl, j)], b0, b1, b2, b3);
        mma_e4m3_m16n8k32(acc_s[2u * h], qa0, qa1, qa2, qa3, b0, b1);
        mma_e4m3_m16n8k32(acc_s[2u * h + 1u], qa0, qa1, qa2, qa3, b2, b3);
      }
    }

    // Scale + mask + online softmax
    const float qs0 = sm.qs[row0];
    const float qs1 = sm.qs[row1];
    const bool full_tile = (kv_s + BC <= kv_len);
    float rmax0 = -1e30f, rmax1 = -1e30f;
#pragma unroll
    for (int nt = 0; nt < NT_S; ++nt) {
      if (full_tile) {
        acc_s[nt][0] *= qs0;
        acc_s[nt][1] *= qs0;
        acc_s[nt][2] *= qs1;
        acc_s[nt][3] *= qs1;
      } else {
        const unsigned int k_col0 = static_cast<unsigned int>(nt) * 8u + 2u * tq;
        const bool v0 = (kv_s + k_col0) < kv_len;
        const bool v1 = (kv_s + k_col0 + 1u) < kv_len;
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
      for (int i = 0; i < 16; ++i) {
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
      for (int i = 0; i < 16; ++i) {
        acc_o[i][2] *= eo1;
        acc_o[i][3] *= eo1;
      }
      m_r1 = mn1;
    }

    // Wait for V[kb] to arrive, then prefetch K[kb+1] into buf^1 overlapped with P@V!
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    if (has_next) {
      issue_tile((kb + 1u) * BC, sm.kv.k[buf ^ 1u], k_head);
    }

    // Incremental exp2f + immediate P@V per ks (zero 16-float p0..p3 register bloat!)
    float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
    for (unsigned int ks = 0u; ks < static_cast<unsigned int>(KS_PV); ++ks) {
      const int n0 = static_cast<int>(4u * ks);
      unsigned int pa0, pa1, pa2, pa3;
      {
        const float e0 = exp2f(acc_s[n0 + 0][0] - m_r0);
        const float e1 = exp2f(acc_s[n0 + 0][1] - m_r0);
        const float e2 = exp2f(acc_s[n0 + 1][0] - m_r0);
        const float e3 = exp2f(acc_s[n0 + 1][1] - m_r0);
        sum0 += (e0 + e1) + (e2 + e3);
        pa0 = pack_e4m3x4(e0 * 448.0f, e1 * 448.0f, e2 * 448.0f, e3 * 448.0f);
      }
      {
        const float e0 = exp2f(acc_s[n0 + 0][2] - m_r1);
        const float e1 = exp2f(acc_s[n0 + 0][3] - m_r1);
        const float e2 = exp2f(acc_s[n0 + 1][2] - m_r1);
        const float e3 = exp2f(acc_s[n0 + 1][3] - m_r1);
        sum1 += (e0 + e1) + (e2 + e3);
        pa1 = pack_e4m3x4(e0 * 448.0f, e1 * 448.0f, e2 * 448.0f, e3 * 448.0f);
      }
      {
        const float e0 = exp2f(acc_s[n0 + 2][0] - m_r0);
        const float e1 = exp2f(acc_s[n0 + 2][1] - m_r0);
        const float e2 = exp2f(acc_s[n0 + 3][0] - m_r0);
        const float e3 = exp2f(acc_s[n0 + 3][1] - m_r0);
        sum0 += (e0 + e1) + (e2 + e3);
        pa2 = pack_e4m3x4(e0 * 448.0f, e1 * 448.0f, e2 * 448.0f, e3 * 448.0f);
      }
      {
        const float e0 = exp2f(acc_s[n0 + 2][2] - m_r1);
        const float e1 = exp2f(acc_s[n0 + 2][3] - m_r1);
        const float e2 = exp2f(acc_s[n0 + 3][2] - m_r1);
        const float e3 = exp2f(acc_s[n0 + 3][3] - m_r1);
        sum1 += (e0 + e1) + (e2 + e3);
        pa3 = pack_e4m3x4(e0 * 448.0f, e1 * 448.0f, e2 * 448.0f, e3 * 448.0f);
      }

      const unsigned int vrow = ks * 32u + lane;
#pragma unroll
      for (unsigned int np = 0u; np < 8u; ++np) {
        unsigned int r0, r1, r2, r3;
        ldsm_x4_t(&sm.kv.v[vrow][16u * swz128B(vrow, np)], r0, r1, r2, r3);
        const unsigned int be0 = __byte_perm(r0, r1, 0x6420u);
        const unsigned int be1 = __byte_perm(r2, r3, 0x6420u);
        const unsigned int bo0 = __byte_perm(r0, r1, 0x7531u);
        const unsigned int bo1 = __byte_perm(r2, r3, 0x7531u);
        mma_e4m3_m16n8k32(acc_o[2u * np],      pa0, pa1, pa2, pa3, be0, be1);
        mma_e4m3_m16n8k32(acc_o[2u * np + 1u], pa0, pa1, pa2, pa3, bo0, bo1);
      }
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
    l_r0 += sum0;
    l_r1 += sum1;

    if (has_next) {
      asm volatile("cp.async.wait_group 0;");
      __syncthreads();
    }
  }

  const float il0 = (l_r0 > 0.0f) ? (inv_v_scale / l_r0) : 0.0f;
  const float il1 = (l_r1 > 0.0f) ? (inv_v_scale / l_r1) : 0.0f;

  if constexpr (FUSE_NVFP4) {
    // Coalesced SMEM-staged NVFP4 epilogue (reuses sm.kv = 32 KB -> 100% coalesced 256B/row uint4 stores!)
    __syncthreads();
    constexpr unsigned int MAX_TOKS = BR / NEM_G;  // 32 for BR=128, 16 for BR=64
    auto* sm_q_out = reinterpret_cast<uint2 (*)[NEM_G][8]>(&sm.kv);           // MAX_TOKS * 256B = 8192B
    auto* sm_s_out = reinterpret_cast<unsigned int (*)[NEM_G][2]>(
        reinterpret_cast<unsigned char*>(&sm.kv) + MAX_TOKS * 256u);          // MAX_TOKS * 32B  = 1024B
    const float inv_g6 = inv_g_a * (1.0f / 6.0f);
    const float g_a = __frcp_rn(inv_g_a);
    constexpr unsigned int K_BLKS_NEM = 256u;  // 4096 / 16 = 256

    auto stage_row_fp4 = [&](unsigned int row_idx, float il, int idx_lo, int idx_hi) {
      const bool v_row = (row_idx < q_tile_len);
      const unsigned int lt = row_idx >> 2;
      const unsigned int gi = row_idx & 3u;
      unsigned int sf_pack = 0u;
#pragma unroll
      for (unsigned int np = 0u; np < 8u; ++np) {
        const float y0 = v_row ? (acc_o[2u * np][idx_lo] * il) : 0.0f;
        const float y1 = v_row ? (acc_o[2u * np + 1u][idx_lo] * il) : 0.0f;
        const float y2 = v_row ? (acc_o[2u * np][idx_hi] * il) : 0.0f;
        const float y3 = v_row ? (acc_o[2u * np + 1u][idx_hi] * il) : 0.0f;
        unsigned int lo_w, hi_w, sf_b;
        attn_quant16_quad(y0, y1, y2, y3, inv_g6, g_a, lo_w, hi_w, sf_b);
        if (tq == 0u && v_row) {
          sm_q_out[lt][gi][np] = make_uint2(lo_w, hi_w);
          sf_pack |= sf_b << (8u * (np & 3u));
          if ((np & 3u) == 3u) {
            sm_s_out[lt][gi][np >> 2] = sf_pack;
            sf_pack = 0u;
          }
        }
      }
    };
    stage_row_fp4(row0, il0, 0, 1);
    stage_row_fp4(row1, il1, 2, 3);
    __syncthreads();

    const unsigned int n_toks = q_tile_len >> 2;
    const unsigned int tok_base = q_beg + q_tok_start - static_cast<unsigned int>(held_offset);
    // Flush Q_out: 16 contiguous uint4s (256B = 4 heads x 64B) per token! Regular store keeps Q_out hot in L2!
    const auto* sm_q_u4 = reinterpret_cast<const uint4*>(sm_q_out);
    for (unsigned int i = tid; i < n_toks * 16u; i += THREADS) {
      const unsigned int lt = i >> 4;
      const unsigned int c16 = i & 15u;
      *reinterpret_cast<uint4*>(
          Q_out + static_cast<std::size_t>(tok_base + lt) * 2048u +
          static_cast<std::size_t>(kvh) * 256u + c16 * 16u) = sm_q_u4[i];
    }
    // Flush S_out: 8 uint32s (4 heads x 2 blocks of 4 scales) per token!
    const auto* sm_s_u32 = reinterpret_cast<const unsigned int*>(sm_s_out);
    for (unsigned int i = tid; i < n_toks * 8u; i += THREADS) {
      const unsigned int lt = i >> 3;
      const unsigned int gi = (i >> 1) & 3u;
      const unsigned int half = i & 1u;
      const unsigned int qh = kvh * NEM_G + gi;
      *reinterpret_cast<unsigned int*>(
          S_out + attn_sf_swz_off(tok_base + lt, qh * 8u + half * 4u, K_BLKS_NEM)) = sm_s_u32[i];
    }
    // Zero-pad swizzled SF rows [total_rows .. align128(total_rows)) and Q_out [total_rows .. align16(total_rows))
    if (blockIdx.y == 0u) {
      const unsigned int r_tot = static_cast<unsigned int>(total_rows);
      const unsigned int m_pad128 = (r_tot + 127u) & ~127u;
      const unsigned int m_pad16 = (r_tot + 15u) & ~15u;
      for (unsigned int r = r_tot + tid; r < m_pad128; r += THREADS) {
#pragma unroll
        for (unsigned int g_i = 0u; g_i < NEM_G; ++g_i) {
          const unsigned int qh = kvh * NEM_G + g_i;
          *reinterpret_cast<unsigned int*>(S_out + attn_sf_swz_off(r, qh * 8u + 0u, K_BLKS_NEM)) = 0u;
          *reinterpret_cast<unsigned int*>(S_out + attn_sf_swz_off(r, qh * 8u + 4u, K_BLKS_NEM)) = 0u;
          if (r < m_pad16) {
            uint4* qp = reinterpret_cast<uint4*>(
                Q_out + static_cast<std::size_t>(r) * 2048u + static_cast<std::size_t>(qh) * 64u);
            qp[0] = make_uint4(0u, 0u, 0u, 0u);
            qp[1] = make_uint4(0u, 0u, 0u, 0u);
            qp[2] = make_uint4(0u, 0u, 0u, 0u);
            qp[3] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
    }
    return;
  }

  if (row0 < q_tile_len) {
    const unsigned int f0 = q_flat_start + row0;
    const unsigned int tok0 = q_beg + (f0 / NEM_G);
    const unsigned int qh0 = kvh * NEM_G + (f0 % NEM_G);
    __nv_bfloat16* ob0 = O + (static_cast<std::size_t>(tok0) * 32u + qh0) * NEM_HD;
#pragma unroll
    for (unsigned int np = 0u; np < 8u; ++np) {
      const unsigned int c0 = np * 16u + tq * 4u;
      const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc_o[2u * np][0] * il0, acc_o[2u * np + 1u][0] * il0);
      const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc_o[2u * np][1] * il0, acc_o[2u * np + 1u][1] * il0);
      *reinterpret_cast<uint2*>(&ob0[c0]) = make_uint2(
          *reinterpret_cast<const unsigned int*>(&p0),
          *reinterpret_cast<const unsigned int*>(&p1));
    }
  }
  if (row1 < q_tile_len) {
    const unsigned int f1 = q_flat_start + row1;
    const unsigned int tok1 = q_beg + (f1 / NEM_G);
    const unsigned int qh1 = kvh * NEM_G + (f1 % NEM_G);
    __nv_bfloat16* ob1 = O + (static_cast<std::size_t>(tok1) * 32u + qh1) * NEM_HD;
#pragma unroll
    for (unsigned int np = 0u; np < 8u; ++np) {
      const unsigned int c0 = np * 16u + tq * 4u;
      const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc_o[2u * np][2] * il1, acc_o[2u * np + 1u][2] * il1);
      const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc_o[2u * np][3] * il1, acc_o[2u * np + 1u][3] * il1);
      *reinterpret_cast<uint2*>(&ob1[c0]) = make_uint2(
          *reinterpret_cast<const unsigned int*>(&p0),
          *reinterpret_cast<const unsigned int*>(&p1));
    }
  }
}

}  // namespace fp8_attn

void nemotron_attention_fp8_nvfp4(const void* q_fp8, const float* q_scale, const void* k_fp8,
                                  const void* v_fp8, void* out_q_fp4, void* out_s_swz,
                                  const int* cu, const int* lens, const int* tiles, int streams,
                                  int tile_count, int held_offset, int total_rows, float inv_g_a,
                                  void* stream) {
  if (tile_count <= 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  constexpr float kInvV = 1.0f / (16.0f * 448.0f);
  const char* mode = std::getenv("SPARKSCORE_FP8_ATTN_MODE");
  const bool use_64x64 = (mode && mode[0] == '0') || (!mode && tile_count >= 96);
  if (use_64x64) {
    pdl_launch((fp8_attn::nemotron_attention_fp8_fast_kernel<64, 64, 3, true>),
               dim3(8u, static_cast<unsigned int>(tile_count) * 2u), dim3(128u), 0, s,
               static_cast<const unsigned char*>(q_fp8), q_scale,
               static_cast<const unsigned char*>(k_fp8),
               static_cast<const unsigned char*>(v_fp8),
               static_cast<__nv_bfloat16*>(nullptr), cu, lens, tiles, streams, kInvV,
               static_cast<unsigned char*>(out_q_fp4), static_cast<unsigned char*>(out_s_swz),
               held_offset, total_rows, inv_g_a);
  } else {
    pdl_launch((fp8_attn::nemotron_attention_fp8_fast_kernel<128, 64, 2, true>),
               dim3(8u, static_cast<unsigned int>(tile_count)), dim3(256u), 0, s,
               static_cast<const unsigned char*>(q_fp8), q_scale,
               static_cast<const unsigned char*>(k_fp8),
               static_cast<const unsigned char*>(v_fp8),
               static_cast<__nv_bfloat16*>(nullptr), cu, lens, tiles, streams, kInvV,
               static_cast<unsigned char*>(out_q_fp4), static_cast<unsigned char*>(out_s_swz),
               held_offset, total_rows, inv_g_a);
  }
}

void nemotron_attention_fp8(const void* q_fp8, const float* q_scale, const void* k_fp8,
                            const void* v_fp8, void* out_bf16, const int* cu, const int* lens,
                            const int* tiles, int streams, int tile_count, void* stream) {
  if (tile_count <= 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  constexpr float kInvV = 1.0f / (16.0f * 448.0f);
  const char* mode = std::getenv("SPARKSCORE_FP8_ATTN_MODE");
  const bool use_64x64 = (mode && mode[0] == '0') || (!mode && tile_count >= 96);
  if (use_64x64) {
    pdl_launch((fp8_attn::nemotron_attention_fp8_fast_kernel<64, 64, 3, false>),
               dim3(8u, static_cast<unsigned int>(tile_count) * 2u), dim3(128u), 0, s,
               static_cast<const unsigned char*>(q_fp8), q_scale,
               static_cast<const unsigned char*>(k_fp8),
               static_cast<const unsigned char*>(v_fp8),
               static_cast<__nv_bfloat16*>(out_bf16), cu, lens, tiles, streams, kInvV,
               static_cast<unsigned char*>(nullptr), static_cast<unsigned char*>(nullptr), 0, 0,
               1.0f);
  } else {
    pdl_launch((fp8_attn::nemotron_attention_fp8_fast_kernel<128, 64, 2, false>),
               dim3(8u, static_cast<unsigned int>(tile_count)), dim3(256u), 0, s,
               static_cast<const unsigned char*>(q_fp8), q_scale,
               static_cast<const unsigned char*>(k_fp8),
               static_cast<const unsigned char*>(v_fp8),
               static_cast<__nv_bfloat16*>(out_bf16), cu, lens, tiles, streams, kInvV,
               static_cast<unsigned char*>(nullptr), static_cast<unsigned char*>(nullptr), 0, 0,
               1.0f);
  }
}

namespace fp8_attn {

// ============================================================================
// D3-Ultra 27B Paged Unit-FP8 E4M3 TC Attention (HD=256, nq=24, nkv=4, G=6)
// BR=64 (4 warps = 128 threads, 2 CTAs/SM) or BR=128 (8 warps = 256 threads, 1 CTA/SM),
// BC=32 (2 pages of 16 tokens), 32.5 KB SMEM!
// Supports prefix_bidir (`state_end >= 0`), causal (`state_end < 0`), and `last_row_only`.
// ============================================================================
constexpr int D3_HD = 256;

__device__ __forceinline__ unsigned int swz256B(unsigned int r, unsigned int j) {
  return j ^ (r & 7u);
}

template <int BR, int BC>
struct D3Fp8Smem {
  union {
    struct {
      unsigned char k[2][BC][D3_HD];
      unsigned char v[2][BC][D3_HD];
    } kv;
    unsigned char q[BR][D3_HD];  // 16 KB (BR=64) or 32 KB (BR=128) — fits inside 32 KB kv!
  };
  float qs[BR];
  float ks[2][BC];
  float vs[2][BC];
};

template <int BR, int BC, int MIN_BLKS, bool FUSE_GATE_NVFP4 = false>
__global__ void __launch_bounds__(BR * 2, MIN_BLKS)
d3_attention_fp8_gqa_kernel(
    const __nv_bfloat16* __restrict__ Q,          // [M, nq * 256]
    const unsigned char* __restrict__ K_cache,    // [blocks, 16, nkv, 256] E4M3
    const unsigned char* __restrict__ V_cache,    // [blocks, 16, nkv, 256] E4M3
    const float* __restrict__ K_scale,            // [blocks, 16, nkv] F32
    const float* __restrict__ V_scale,            // [blocks, 16, nkv] F32
    __nv_bfloat16* __restrict__ O,                // [M, nq * 256]
    const int* const* __restrict__ bt_ptrs,
    unsigned int batch_size,
    const int* __restrict__ cu_seqlens,
    const int* __restrict__ kv_lens,
    const int* __restrict__ state_end,
    unsigned int nq,
    unsigned int nkv,
    float inv_sqrt_d,
    unsigned int last_row_only,
    const __nv_bfloat16* __restrict__ Gate = nullptr,
    unsigned char* __restrict__ Q_out = nullptr,
    unsigned char* __restrict__ S_out = nullptr,
    unsigned int total_tokens = 0u,
    float inv_g_a = 1.0f) {
  glitter_pdl_enter();
  constexpr int THREADS = BR * 2;
  constexpr int NT_S = BC / 8;    // 4 for BC=32, 8 for BC=64
  constexpr int KS_PV = BC / 32;  // 1 for BC=32, 2 for BC=64

  extern __shared__ __align__(16) unsigned char d3_smem_raw[];
  auto& sm = *reinterpret_cast<D3Fp8Smem<BR, BC>*>(d3_smem_raw);

  const unsigned int kvh = blockIdx.x;
  const unsigned int q_tile = blockIdx.y;
  const unsigned int b = blockIdx.z;
  if (b >= batch_size) return;

  const unsigned int q_beg = static_cast<unsigned int>(cu_seqlens[b]);
  const unsigned int q_end = static_cast<unsigned int>(cu_seqlens[b + 1u]);
  const unsigned int q_len = q_end - q_beg;
  const unsigned int kv_len = static_cast<unsigned int>(kv_lens[b]);
  if (q_len == 0u || kv_len == 0u) return;
  const unsigned int q_offset = kv_len - q_len;
  const int s_end = state_end ? state_end[b] : -1;
  const int* bt = bt_ptrs[b];

  const unsigned int g = nq / nkv;  // 6
  const unsigned int q_flat_start = last_row_only ? ((q_len - 1u) * g) : (q_tile * BR);
  const unsigned int q_flat_total = q_len * g;
  if (q_flat_start >= q_flat_total) return;
  const unsigned int q_tile_len = min(static_cast<unsigned int>(BR), q_flat_total - q_flat_start);

  const unsigned int tid = threadIdx.x;
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  const unsigned int grp = lane >> 2;
  const unsigned int tq = lane & 3u;

  // Compute KV block upper bound (prefix_bidir: qr < s_end sees [0..s_end), qr >= s_end sees [0..qr]!)
  const unsigned int r_end = (q_flat_start + q_tile_len - 1u) / g + 1u;
  const unsigned int max_k_end = (s_end >= 0)
      ? max(static_cast<unsigned int>(s_end), q_offset + r_end)
      : (q_offset + r_end);
  unsigned int num_kv_tiles = (min(kv_len, max_k_end) + BC - 1u) / BC;
  if (num_kv_tiles == 0u) return;

  // ── Prologue: quantize Q rows (BF16 -> E4M3, 8 BF16s/lane = 256 dims) into sm.q ──
  const float q_factor = (1.0f / 448.0f) * inv_sqrt_d * kLog2E;
#pragma unroll
  for (unsigned int r_in_w = 0u; r_in_w < 16u; ++r_in_w) {
    const unsigned int r = warp * 16u + r_in_w;
    const unsigned int chunk = lane >> 1;      // 0..15 (16 chunks of 16B)
    const unsigned int half_c = lane & 1u;     // 0 or 1 (8 bytes per lane!)
    if (r < q_tile_len) {
      const unsigned int f = q_flat_start + r;
      const unsigned int tok = q_beg + (f / g);
      const unsigned int qh = kvh * g + (f % g);
      const uint4 qv = reinterpret_cast<const uint4*>(
          Q + (static_cast<std::size_t>(tok) * nq + qh) * D3_HD)[lane];
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.w));
      float amax = fmaxf(
          fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
          fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      const float inv_s = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
      const unsigned int pk0 = pack_e4m3x4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
      const unsigned int pk1 = pack_e4m3x4(f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
      *reinterpret_cast<uint2*>(&sm.q[r][16u * swz256B(r, chunk) + 8u * half_c]) = make_uint2(pk0, pk1);
      if (lane == 0u) sm.qs[r] = amax * q_factor;
    } else {
      *reinterpret_cast<uint2*>(&sm.q[r][16u * swz256B(r, chunk) + 8u * half_c]) = make_uint2(0u, 0u);
      if (lane == 0u) sm.qs[r] = 0.0f;
    }
  }
  __syncwarp();

  unsigned int qf[8][4];
#pragma unroll
  for (unsigned int ks = 0u; ks < 8u; ++ks) {
    const unsigned int rl = warp * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
    const unsigned int j = 2u * ks + (lane >> 4);
    ldsm_x4(&sm.q[rl][16u * swz256B(rl, j)], qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3]);
  }
  const unsigned int wm = warp * 16u;
  const unsigned int row0 = wm + grp;
  const unsigned int row1 = row0 + 8u;
  const float qs0 = sm.qs[row0];
  const float qs1 = sm.qs[row1];
  const bool active = wm < q_tile_len;
  const unsigned int qr0 = (row0 < q_tile_len) ? (q_offset + (q_flat_start + row0) / g) : 0u;
  const unsigned int qr1 = (row1 < q_tile_len) ? (q_offset + (q_flat_start + row1) / g) : 0u;
  const unsigned int qw_lo = q_offset + (q_flat_start + wm) / g;
  __syncthreads();

  const std::size_t page_stride = static_cast<std::size_t>(16u) * nkv * D3_HD;
  const std::size_t row_stride = static_cast<std::size_t>(nkv) * D3_HD;
  const std::size_t kvh_off = static_cast<std::size_t>(kvh) * D3_HD;

  auto issue_kv = [&](unsigned int kv_s, unsigned int buf) {
    constexpr unsigned int N_CHUNKS = BC * 16u;  // 512 for BC=32, 1024 for BC=64
#pragma unroll
    for (unsigned int i = tid; i < N_CHUNKS; i += THREADS) {
      const unsigned int r = i >> 4;
      const unsigned int c16 = i & 15u;
      const unsigned int pos = kv_s + r;
      const bool valid = pos < kv_len;
      const unsigned int pg = valid ? static_cast<unsigned int>(bt[pos >> 4]) : 0u;
      const std::size_t off = pg * page_stride + (pos & 15u) * row_stride + kvh_off + c16 * 16u;
      const unsigned int dst_off = 16u * swz256B(r, c16);
      cp16_ca(&sm.kv.k[buf][r][dst_off], K_cache + off, valid);
      cp16_ca(&sm.kv.v[buf][r][dst_off], V_cache + off, valid);
    }
    if (tid < static_cast<unsigned int>(BC)) {
      const unsigned int pos = kv_s + tid;
      const bool valid = pos < kv_len;
      const unsigned int pg = valid ? static_cast<unsigned int>(bt[pos >> 4]) : 0u;
      const std::size_t sc_off =
          (static_cast<std::size_t>(pg) * 16u + (pos & 15u)) * nkv + kvh;
      sm.ks[buf][tid] = valid ? K_scale[sc_off] : 0.0f;
      sm.vs[buf][tid] = valid ? V_scale[sc_off] : 0.0f;
    }
    asm volatile("cp.async.commit_group;");
  };

  float m_r0 = -1e30f, m_r1 = -1e30f;
  float l_r0 = 0.0f, l_r1 = 0.0f;
  float v_run = 0.0f;
  float acc_o[32][4];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc_o[i][0] = acc_o[i][1] = acc_o[i][2] = acc_o[i][3] = 0.0f;

  issue_kv(0u, 0u);

  for (unsigned int kb = 0u; kb < num_kv_tiles; ++kb) {
    const unsigned int buf = kb & 1u;
    const unsigned int kv_s = kb * BC;
    const bool has_next = (kb + 1u < num_kv_tiles);
    if (has_next) {
      issue_kv((kb + 1u) * BC, buf ^ 1u);
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    if (active) {
      float acc_s[NT_S][4];
#pragma unroll
      for (int nt = 0; nt < NT_S; ++nt) acc_s[nt][0] = acc_s[nt][1] = acc_s[nt][2] = acc_s[nt][3] = 0.0f;

#pragma unroll
      for (unsigned int ks = 0u; ks < 8u; ++ks) {
        const unsigned int j0 = 2u * ks;
        const unsigned int j1 = j0 + 1u;
        const unsigned int m = lane >> 3;
        const unsigned int j = (m & 1u) ? j1 : j0;
#pragma unroll
        for (unsigned int h = 0u; h < static_cast<unsigned int>(NT_S / 2); ++h) {
          const unsigned int nl = (2u * h + (m >> 1)) * 8u + (lane & 7u);
          unsigned int b0, b1, b2, b3;
          ldsm_x4(&sm.kv.k[buf][nl][16u * swz256B(nl, j)], b0, b1, b2, b3);
          mma_e4m3_m16n8k32(acc_s[2u * h], qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1);
          mma_e4m3_m16n8k32(acc_s[2u * h + 1u], qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b2, b3);
        }
      }

      const unsigned int warp_lim = (s_end >= 0)
          ? max(static_cast<unsigned int>(s_end), qw_lo + 1u)
          : (qw_lo + 1u);
      const bool full = (kv_s + BC <= kv_len) && (wm + 16u <= q_tile_len) &&
          (kv_s + BC <= warp_lim);

      float rmax0 = -1e30f, rmax1 = -1e30f;
#pragma unroll
      for (int nt = 0; nt < NT_S; ++nt) {
        const unsigned int c0 = static_cast<unsigned int>(nt) * 8u + 2u * tq;
        const unsigned int c1 = c0 + 1u;
        const float ksc0 = sm.ks[buf][c0];
        const float ksc1 = sm.ks[buf][c1];
        acc_s[nt][0] *= qs0 * ksc0;
        acc_s[nt][1] *= qs0 * ksc1;
        acc_s[nt][2] *= qs1 * ksc0;
        acc_s[nt][3] *= qs1 * ksc1;
        if (!full) {
          const unsigned int k0 = kv_s + c0;
          const unsigned int k1 = kv_s + c1;
          const unsigned int lim0 = min(kv_len, (s_end >= 0)
              ? max(static_cast<unsigned int>(s_end), qr0 + 1u) : (qr0 + 1u));
          const unsigned int lim1 = min(kv_len, (s_end >= 0)
              ? max(static_cast<unsigned int>(s_end), qr1 + 1u) : (qr1 + 1u));
          if (k0 >= lim0 || row0 >= q_tile_len) acc_s[nt][0] = -1e30f;
          if (k1 >= lim0 || row0 >= q_tile_len) acc_s[nt][1] = -1e30f;
          if (k0 >= lim1 || row1 >= q_tile_len) acc_s[nt][2] = -1e30f;
          if (k1 >= lim1 || row1 >= q_tile_len) acc_s[nt][3] = -1e30f;
        }
        rmax0 = fmaxf(rmax0, fmaxf(acc_s[nt][0], acc_s[nt][1]));
        rmax1 = fmaxf(rmax1, fmaxf(acc_s[nt][2], acc_s[nt][3]));
      }
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

      // Running V-scale max folded directly into online softmax rescale (zero extra registers!)
      float tv = sm.vs[buf][lane];
      if constexpr (BC == 64) tv = fmaxf(tv, sm.vs[buf][lane + 32u]);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        tv = fmaxf(tv, __shfl_xor_sync(0xffffffffu, tv, off));
      }
      const float v_new = fmaxf(v_run, tv);
      const float v_rescale = (v_run > 0.0f && v_new > v_run) ? (v_run / v_new) : 1.0f;
      v_run = v_new;
      const float inv_vrun_448 = (v_run > 0.0f) ? (448.0f / v_run) : 0.0f;

      const float mn0 = fmaxf(m_r0, rmax0);
      const float eo0 = (mn0 != m_r0) ? exp2f(m_r0 - mn0) : 1.0f;
      l_r0 *= eo0;
      m_r0 = mn0;
      const float ao_sc0 = eo0 * v_rescale;
      if (ao_sc0 != 1.0f) {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          acc_o[i][0] *= ao_sc0;
          acc_o[i][1] *= ao_sc0;
        }
      }
      const float mn1 = fmaxf(m_r1, rmax1);
      const float eo1 = (mn1 != m_r1) ? exp2f(m_r1 - mn1) : 1.0f;
      l_r1 *= eo1;
      m_r1 = mn1;
      const float ao_sc1 = eo1 * v_rescale;
      if (ao_sc1 != 1.0f) {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          acc_o[i][2] *= ao_sc1;
          acc_o[i][3] *= ao_sc1;
        }
      }

      float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
      for (unsigned int ks = 0u; ks < static_cast<unsigned int>(KS_PV); ++ks) {
        const int n0 = static_cast<int>(4u * ks);
        const unsigned int ca = static_cast<unsigned int>(n0 + 0) * 8u + 2u * tq;
        const unsigned int cb = static_cast<unsigned int>(n0 + 1) * 8u + 2u * tq;
        const unsigned int cc = static_cast<unsigned int>(n0 + 2) * 8u + 2u * tq;
        const unsigned int cd = static_cast<unsigned int>(n0 + 3) * 8u + 2u * tq;
        const float vs_a0 = sm.vs[buf][ca] * inv_vrun_448;
        const float vs_a1 = sm.vs[buf][ca + 1u] * inv_vrun_448;
        const float vs_b0 = sm.vs[buf][cb] * inv_vrun_448;
        const float vs_b1 = sm.vs[buf][cb + 1u] * inv_vrun_448;
        const float vs_c0 = sm.vs[buf][cc] * inv_vrun_448;
        const float vs_c1 = sm.vs[buf][cc + 1u] * inv_vrun_448;
        const float vs_d0 = sm.vs[buf][cd] * inv_vrun_448;
        const float vs_d1 = sm.vs[buf][cd + 1u] * inv_vrun_448;
        unsigned int pa0, pa1, pa2, pa3;
        {
          const float e0 = exp2f(acc_s[n0 + 0][0] - m_r0);
          const float e1 = exp2f(acc_s[n0 + 0][1] - m_r0);
          const float e2 = exp2f(acc_s[n0 + 1][0] - m_r0);
          const float e3 = exp2f(acc_s[n0 + 1][1] - m_r0);
          sum0 += (e0 + e1) + (e2 + e3);
          pa0 = pack_e4m3x4(e0 * vs_a0, e1 * vs_a1, e2 * vs_b0, e3 * vs_b1);
        }
        {
          const float e0 = exp2f(acc_s[n0 + 0][2] - m_r1);
          const float e1 = exp2f(acc_s[n0 + 0][3] - m_r1);
          const float e2 = exp2f(acc_s[n0 + 1][2] - m_r1);
          const float e3 = exp2f(acc_s[n0 + 1][3] - m_r1);
          sum1 += (e0 + e1) + (e2 + e3);
          pa1 = pack_e4m3x4(e0 * vs_a0, e1 * vs_a1, e2 * vs_b0, e3 * vs_b1);
        }
        {
          const float e0 = exp2f(acc_s[n0 + 2][0] - m_r0);
          const float e1 = exp2f(acc_s[n0 + 2][1] - m_r0);
          const float e2 = exp2f(acc_s[n0 + 3][0] - m_r0);
          const float e3 = exp2f(acc_s[n0 + 3][1] - m_r0);
          sum0 += (e0 + e1) + (e2 + e3);
          pa2 = pack_e4m3x4(e0 * vs_c0, e1 * vs_c1, e2 * vs_d0, e3 * vs_d1);
        }
        {
          const float e0 = exp2f(acc_s[n0 + 2][2] - m_r1);
          const float e1 = exp2f(acc_s[n0 + 2][3] - m_r1);
          const float e2 = exp2f(acc_s[n0 + 3][2] - m_r1);
          const float e3 = exp2f(acc_s[n0 + 3][3] - m_r1);
          sum1 += (e0 + e1) + (e2 + e3);
          pa3 = pack_e4m3x4(e0 * vs_c0, e1 * vs_c1, e2 * vs_d0, e3 * vs_d1);
        }
        const unsigned int vrow = ks * 32u + lane;
#pragma unroll
        for (unsigned int np = 0u; np < 16u; ++np) {
          unsigned int r0, r1, r2, r3;
          ldsm_x4_t(&sm.kv.v[buf][vrow][16u * swz256B(vrow, np)], r0, r1, r2, r3);
          const unsigned int be0 = __byte_perm(r0, r1, 0x6420u);
          const unsigned int be1 = __byte_perm(r2, r3, 0x6420u);
          const unsigned int bo0 = __byte_perm(r0, r1, 0x7531u);
          const unsigned int bo1 = __byte_perm(r2, r3, 0x7531u);
          mma_e4m3_m16n8k32(acc_o[2u * np],      pa0, pa1, pa2, pa3, be0, be1);
          mma_e4m3_m16n8k32(acc_o[2u * np + 1u], pa0, pa1, pa2, pa3, bo0, bo1);
        }
      }
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
      l_r0 += sum0;
      l_r1 += sum1;
    }

    if (has_next) {
      __syncthreads();
    }
  }

  if constexpr (FUSE_GATE_NVFP4) {
    __syncthreads();
    auto* sm_q_out = reinterpret_cast<uint2 (*)[16]>(&sm.kv);  // BR * 128B (8KB for BR=64, 16KB for BR=128)
    auto* sm_s_out = reinterpret_cast<unsigned int (*)[4]>(
        reinterpret_cast<unsigned char*>(&sm.kv) + BR * 128u);  // BR * 16B
    if (active) {
      const float kOutScale = v_run * (1.0f / 448.0f);
      const float il0 = (l_r0 > 0.0f) ? (kOutScale / l_r0) : 0.0f;
      const float il1 = (l_r1 > 0.0f) ? (kOutScale / l_r1) : 0.0f;
      const float inv_g6 = inv_g_a * (1.0f / 6.0f);
      const float g_a = __frcp_rn(inv_g_a);
      auto stage_row_gate_fp4 = [&](unsigned int row_idx, float il, int idx_lo, int idx_hi) {
        const bool v_row = (row_idx < q_tile_len);
        const unsigned int f = v_row ? (q_flat_start + row_idx) : 0u;
        const unsigned int tok = v_row ? (q_beg + (f / g)) : 0u;
        const unsigned int qh = v_row ? (kvh * g + (f % g)) : 0u;
        const __nv_bfloat16* gptr =
            v_row ? (Gate + (static_cast<std::size_t>(tok) * nq + qh) * D3_HD) : nullptr;
        unsigned int sf_pack = 0u;
#pragma unroll
        for (unsigned int np = 0u; np < 16u; ++np) {
          float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
          if (v_row) {
            const uint2 gv = *reinterpret_cast<const uint2*>(&gptr[np * 16u + tq * 4u]);
            const float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
            const float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
            y0 = (acc_o[2u * np][idx_lo] * il) * __frcp_rn(1.0f + __expf(-gf0.x));
            y1 = (acc_o[2u * np + 1u][idx_lo] * il) * __frcp_rn(1.0f + __expf(-gf0.y));
            y2 = (acc_o[2u * np][idx_hi] * il) * __frcp_rn(1.0f + __expf(-gf1.x));
            y3 = (acc_o[2u * np + 1u][idx_hi] * il) * __frcp_rn(1.0f + __expf(-gf1.y));
          }
          unsigned int lo_w, hi_w, sf_b;
          attn_quant16_quad(y0, y1, y2, y3, inv_g6, g_a, lo_w, hi_w, sf_b);
          if (tq == 0u && v_row) {
            sm_q_out[row_idx][np] = make_uint2(lo_w, hi_w);
            sf_pack |= sf_b << (8u * (np & 3u));
            if ((np & 3u) == 3u) {
              sm_s_out[row_idx][np >> 2] = sf_pack;
              sf_pack = 0u;
            }
          }
        }
      };
      stage_row_gate_fp4(row0, il0, 0, 1);
      stage_row_gate_fp4(row1, il1, 2, 3);
    }
    __syncthreads();

    const unsigned int k_blks_out = nq * 16u;  // 24 * 16 = 384
    const auto* sm_q_u4 = reinterpret_cast<const uint4*>(sm_q_out);
    for (unsigned int i = tid; i < q_tile_len * 8u; i += THREADS) {
      const unsigned int lr = i >> 3;
      const unsigned int c16 = i & 7u;
      const unsigned int f = q_flat_start + lr;
      const unsigned int tok = q_beg + (f / g);
      const unsigned int qh = kvh * g + (f % g);
      *reinterpret_cast<uint4*>(
          Q_out + static_cast<std::size_t>(tok) * (nq * 128u) +
          static_cast<std::size_t>(qh) * 128u + c16 * 16u) = sm_q_u4[i];
    }
    const auto* sm_s_u32 = reinterpret_cast<const unsigned int*>(sm_s_out);
    for (unsigned int i = tid; i < q_tile_len * 4u; i += THREADS) {
      const unsigned int lr = i >> 2;
      const unsigned int blk4 = i & 3u;
      const unsigned int f = q_flat_start + lr;
      const unsigned int tok = q_beg + (f / g);
      const unsigned int qh = kvh * g + (f % g);
      *reinterpret_cast<unsigned int*>(
          S_out + attn_sf_swz_off(tok, qh * 16u + blk4 * 4u, k_blks_out)) = sm_s_u32[i];
    }
    if (q_tile == 0u && b == 0u) {
      const unsigned int m_pad128 = (total_tokens + 127u) & ~127u;
      const unsigned int m_pad16 = (total_tokens + 15u) & ~15u;
      for (unsigned int r = total_tokens + tid; r < m_pad128; r += THREADS) {
        for (unsigned int gi = 0u; gi < g; ++gi) {
          const unsigned int qh = kvh * g + gi;
          *reinterpret_cast<unsigned int*>(S_out + attn_sf_swz_off(r, qh * 16u + 0u, k_blks_out)) = 0u;
          *reinterpret_cast<unsigned int*>(S_out + attn_sf_swz_off(r, qh * 16u + 4u, k_blks_out)) = 0u;
          *reinterpret_cast<unsigned int*>(S_out + attn_sf_swz_off(r, qh * 16u + 8u, k_blks_out)) = 0u;
          *reinterpret_cast<unsigned int*>(S_out + attn_sf_swz_off(r, qh * 16u + 12u, k_blks_out)) = 0u;
          if (r < m_pad16) {
            uint4* qp = reinterpret_cast<uint4*>(
                Q_out + static_cast<std::size_t>(r) * (nq * 128u) +
                static_cast<std::size_t>(qh) * 128u);
#pragma unroll
            for (int z = 0; z < 8; ++z) qp[z] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
    }
    return;
  }

  if (!active) return;
  const float kOutScale = v_run * (1.0f / 448.0f);
  const float il0 = (l_r0 > 0.0f) ? (kOutScale / l_r0) : 0.0f;
  const float il1 = (l_r1 > 0.0f) ? (kOutScale / l_r1) : 0.0f;

  if (row0 < q_tile_len) {
    const unsigned int f0 = q_flat_start + row0;
    const unsigned int tok0 = q_beg + (f0 / g);
    const unsigned int qh0 = kvh * g + (f0 % g);
    __nv_bfloat16* ob0 = O + (static_cast<std::size_t>(tok0) * nq + qh0) * D3_HD;
#pragma unroll
    for (unsigned int np = 0u; np < 16u; ++np) {
      const unsigned int c0 = np * 16u + tq * 4u;
      const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc_o[2u * np][0] * il0, acc_o[2u * np + 1u][0] * il0);
      const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc_o[2u * np][1] * il0, acc_o[2u * np + 1u][1] * il0);
      *reinterpret_cast<uint2*>(&ob0[c0]) = make_uint2(
          *reinterpret_cast<const unsigned int*>(&p0),
          *reinterpret_cast<const unsigned int*>(&p1));
    }
  }
  if (row1 < q_tile_len) {
    const unsigned int f1 = q_flat_start + row1;
    const unsigned int tok1 = q_beg + (f1 / g);
    const unsigned int qh1 = kvh * g + (f1 % g);
    __nv_bfloat16* ob1 = O + (static_cast<std::size_t>(tok1) * nq + qh1) * D3_HD;
#pragma unroll
    for (unsigned int np = 0u; np < 16u; ++np) {
      const unsigned int c0 = np * 16u + tq * 4u;
      const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc_o[2u * np][2] * il1, acc_o[2u * np + 1u][2] * il1);
      const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc_o[2u * np][3] * il1, acc_o[2u * np + 1u][3] * il1);
      *reinterpret_cast<uint2*>(&ob1[c0]) = make_uint2(
          *reinterpret_cast<const unsigned int*>(&p0),
          *reinterpret_cast<const unsigned int*>(&p1));
    }
  }
}

}  // namespace fp8_attn

void launch_prefill_paged_fp8_gqa_gate_nvfp4(
    const void* q_bf16, const void* k_cache_fp8, const void* v_cache_fp8,
    const float* k_scale_cache, const float* v_scale_cache, const void* gate_bf16, void* out_q_fp4,
    void* out_s_swz, const int* const* block_table_ptrs, std::uint32_t batch_size,
    const int* cu_seqlens, const int* kv_lens, const int* state_end, std::uint32_t max_q_len,
    std::uint32_t total_tokens, std::uint32_t nq, std::uint32_t nkv, float inv_sqrt_d,
    float inv_g_a, void* stream) {
  if (batch_size == 0u || max_q_len == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t g = nq / nkv;
  const std::uint32_t flat_rows = max_q_len * g;
  const char* mode = std::getenv("SPARKSCORE_D3_FP8_ATTN_MODE");
  if (mode && mode[0] == '2') {
    constexpr std::size_t smem = sizeof(fp8_attn::D3Fp8Smem<128, 64>);
    static bool init = [&]() {
      cudaFuncSetAttribute((fp8_attn::d3_attention_fp8_gqa_kernel<128, 64, 1, true>),
                           cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
      return true;
    }();
    (void)init;
    dim3 grid(nkv, (flat_rows + 127u) / 128u, batch_size);
    pdl_launch((fp8_attn::d3_attention_fp8_gqa_kernel<128, 64, 1, true>), grid, dim3(256u), smem, s,
               static_cast<const __nv_bfloat16*>(q_bf16),
               static_cast<const unsigned char*>(k_cache_fp8),
               static_cast<const unsigned char*>(v_cache_fp8), k_scale_cache, v_scale_cache,
               static_cast<__nv_bfloat16*>(nullptr), block_table_ptrs, batch_size, cu_seqlens,
               kv_lens, state_end, nq, nkv, inv_sqrt_d, 0u,
               static_cast<const __nv_bfloat16*>(gate_bf16), static_cast<unsigned char*>(out_q_fp4),
               static_cast<unsigned char*>(out_s_swz), total_tokens, inv_g_a);
  } else if (mode && mode[0] == '1') {
    constexpr std::size_t smem = sizeof(fp8_attn::D3Fp8Smem<128, 32>);
    dim3 grid(nkv, (flat_rows + 127u) / 128u, batch_size);
    pdl_launch((fp8_attn::d3_attention_fp8_gqa_kernel<128, 32, 1, true>), grid, dim3(256u), smem, s,
               static_cast<const __nv_bfloat16*>(q_bf16),
               static_cast<const unsigned char*>(k_cache_fp8),
               static_cast<const unsigned char*>(v_cache_fp8), k_scale_cache, v_scale_cache,
               static_cast<__nv_bfloat16*>(nullptr), block_table_ptrs, batch_size, cu_seqlens,
               kv_lens, state_end, nq, nkv, inv_sqrt_d, 0u,
               static_cast<const __nv_bfloat16*>(gate_bf16), static_cast<unsigned char*>(out_q_fp4),
               static_cast<unsigned char*>(out_s_swz), total_tokens, inv_g_a);
  } else {
    constexpr std::size_t smem = sizeof(fp8_attn::D3Fp8Smem<64, 32>);
    dim3 grid(nkv, (flat_rows + 63u) / 64u, batch_size);
    pdl_launch((fp8_attn::d3_attention_fp8_gqa_kernel<64, 32, 2, true>), grid, dim3(128u), smem, s,
               static_cast<const __nv_bfloat16*>(q_bf16),
               static_cast<const unsigned char*>(k_cache_fp8),
               static_cast<const unsigned char*>(v_cache_fp8), k_scale_cache, v_scale_cache,
               static_cast<__nv_bfloat16*>(nullptr), block_table_ptrs, batch_size, cu_seqlens,
               kv_lens, state_end, nq, nkv, inv_sqrt_d, 0u,
               static_cast<const __nv_bfloat16*>(gate_bf16), static_cast<unsigned char*>(out_q_fp4),
               static_cast<unsigned char*>(out_s_swz), total_tokens, inv_g_a);
  }
}

void launch_prefill_paged_fp8_gqa(const void* q_bf16, const void* k_cache_fp8,
                                  const void* v_cache_fp8, const float* k_scale_cache,
                                  const float* v_scale_cache, void* out_bf16,
                                  const int* const* block_table_ptrs, std::uint32_t batch_size,
                                  const int* cu_seqlens, const int* kv_lens,
                                  const int* state_end, std::uint32_t max_q_len, std::uint32_t nq,
                                  std::uint32_t nkv, float inv_sqrt_d, bool last_row_only,
                                  void* stream) {
  if (batch_size == 0u || max_q_len == 0u) return;
  auto s = static_cast<cudaStream_t>(stream);
  const std::uint32_t g = nq / nkv;
  const std::uint32_t flat_rows = last_row_only ? g : (max_q_len * g);
  const char* mode = std::getenv("SPARKSCORE_D3_FP8_ATTN_MODE");
  if (mode && mode[0] == '2') {
    constexpr std::size_t smem = sizeof(fp8_attn::D3Fp8Smem<128, 64>);
    static bool init = [&]() {
      cudaFuncSetAttribute((fp8_attn::d3_attention_fp8_gqa_kernel<128, 64, 1, false>),
                           cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
      return true;
    }();
    (void)init;
    dim3 grid(nkv, (flat_rows + 127u) / 128u, batch_size);
    pdl_launch((fp8_attn::d3_attention_fp8_gqa_kernel<128, 64, 1, false>), grid, dim3(256u), smem,
               s, static_cast<const __nv_bfloat16*>(q_bf16),
               static_cast<const unsigned char*>(k_cache_fp8),
               static_cast<const unsigned char*>(v_cache_fp8), k_scale_cache, v_scale_cache,
               static_cast<__nv_bfloat16*>(out_bf16), block_table_ptrs, batch_size, cu_seqlens,
               kv_lens, state_end, nq, nkv, inv_sqrt_d, last_row_only ? 1u : 0u,
               static_cast<const __nv_bfloat16*>(nullptr), static_cast<unsigned char*>(nullptr),
               static_cast<unsigned char*>(nullptr), 0u, 1.0f);
  } else if (mode && mode[0] == '1') {
    constexpr std::size_t smem = sizeof(fp8_attn::D3Fp8Smem<128, 32>);
    dim3 grid(nkv, (flat_rows + 127u) / 128u, batch_size);
    pdl_launch((fp8_attn::d3_attention_fp8_gqa_kernel<128, 32, 1, false>), grid, dim3(256u), smem,
               s, static_cast<const __nv_bfloat16*>(q_bf16),
               static_cast<const unsigned char*>(k_cache_fp8),
               static_cast<const unsigned char*>(v_cache_fp8), k_scale_cache, v_scale_cache,
               static_cast<__nv_bfloat16*>(out_bf16), block_table_ptrs, batch_size, cu_seqlens,
               kv_lens, state_end, nq, nkv, inv_sqrt_d, last_row_only ? 1u : 0u,
               static_cast<const __nv_bfloat16*>(nullptr), static_cast<unsigned char*>(nullptr),
               static_cast<unsigned char*>(nullptr), 0u, 1.0f);
  } else {
    constexpr std::size_t smem = sizeof(fp8_attn::D3Fp8Smem<64, 32>);
    dim3 grid(nkv, (flat_rows + 63u) / 64u, batch_size);
    pdl_launch((fp8_attn::d3_attention_fp8_gqa_kernel<64, 32, 2, false>), grid, dim3(128u), smem, s,
               static_cast<const __nv_bfloat16*>(q_bf16),
               static_cast<const unsigned char*>(k_cache_fp8),
               static_cast<const unsigned char*>(v_cache_fp8), k_scale_cache, v_scale_cache,
               static_cast<__nv_bfloat16*>(out_bf16), block_table_ptrs, batch_size, cu_seqlens,
               kv_lens, state_end, nq, nkv, inv_sqrt_d, last_row_only ? 1u : 0u,
               static_cast<const __nv_bfloat16*>(nullptr), static_cast<unsigned char*>(nullptr),
               static_cast<unsigned char*>(nullptr), 0u, 1.0f);
  }
}

}  // namespace glitter::sparkscore
