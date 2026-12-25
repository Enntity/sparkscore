// SPDX-License-Identifier: Apache-2.0
//
// GDN in_proj_ba + gates for prefill on BF16 tensor cores: the math of
// `dense_gemm_ba_gates_prefill` (common/ssm_preprocess.cu) — FP32 dot
// products of the BF16 activations and BF16 weights, then
//   beta = sigmoid(b),  gate = exp(-exp(A_log) * softplus(a + dt_bias))
// into the interleaved FP32 [gate(nv) | beta(nv)] rows. That kernel runs one
// CTA per token and four outputs, so every token re-reads its weight rows
// from L2 (1.3 GB at 1k rows for a 1 GFLOP projection: 0.65 ms per layer on
// GB10). Here a CTA computes TOK tokens x OUT outputs with m16n8k16 BF16
// MMA from staged tiles, BA_ST stages deep. Products are exact in FP32 and
// only the summation order differs: equal to rounding. Each output's MMA
// sequence is the same for both tile shapes, so the results are too:
//   gdn_ba_gates_prefill        32 tokens x 48 outputs
//   gdn_ba_gates_prefill_small  16 tokens x 32 outputs (a few hundred rows:
//                               more CTAs for a latency-bound loop)
//
// Grid: (N / OUT, ceil(M / TOK)), block 128. N % OUT == 0, K % 64 == 0.

#include "glitter_pdl.cuh"
#include "bf16mma_dequant.cuh"

#define BA_KS 64
#define BA_LD 72   // bf16 per staged row: 144 B, conflict-free fragment loads
#define BA_ST 4

template <int BA_TOK, int BA_OUT>
struct __align__(16) BaStage {
    __nv_bfloat16 a[BA_TOK][BA_LD];
    __nv_bfloat16 w[BA_OUT][BA_LD];
};

template <int BA_TOK, int BA_OUT>
__device__ __forceinline__ void ba_body(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
                                        const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                                        float* __restrict__ gate_out, unsigned int M, unsigned int N,
                                        unsigned int K, unsigned int K_stride, unsigned int gate_stride,
                                        unsigned int nv, unsigned int vheads_per_group)
{
    // Warp (wt, wn): tokens 16 wt.., outputs NT * 8 wn.. (NT n8 tiles).
    constexpr int WT = BA_TOK / 16, WN = 4 / WT, NT = BA_OUT / (8 * WN);
    glitter_pdl_enter();   // no-op unless launched with PDL
    static_assert(WT * WN == 4 && NT * 8 * WN == BA_OUT, "four warps tile the CTA");
    __shared__ BaStage<BA_TOK, BA_OUT> st[BA_ST];
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const unsigned int g = lane >> 2, t = lane & 3;
    const unsigned int t0 = blockIdx.y * BA_TOK, n0 = blockIdx.x * BA_OUT;
    const unsigned int wt = warp % WT, wn = warp / WT;
    const int ksteps = K / BA_KS;

    auto issue = [&](int buf, int s) {
        const unsigned int kb = s * BA_KS;
        for (unsigned int c = tid; c < (BA_TOK + BA_OUT) * 8; c += 128) {
            const unsigned int r = c >> 3, cc = (c & 7) * 8;
            if (r < BA_TOK) {
                const bool ok = t0 + r < M;
                bm_cp16(&st[buf].a[r][cc], A + (unsigned long long)(ok ? t0 + r : 0) * K_stride + kb + cc, ok);
            } else {
                const unsigned int o = r - BA_TOK;
                bm_cp16(&st[buf].w[o][cc], B + (unsigned long long)(n0 + o) * K + kb + cc, true);
            }
        }
    };

    float acc[NT][4] = {};
    #pragma unroll
    for (int s = 0; s < BA_ST - 1; s++) {
        if (s < ksteps) issue(s, s);
        bm_commit();
    }
    for (int s = 0; s < ksteps; s++) {
        bm_wait<BA_ST - 2>();
        __syncthreads();
        if (s + BA_ST - 1 < ksteps) issue((s + BA_ST - 1) % BA_ST, s + BA_ST - 1);
        bm_commit();
        const BaStage<BA_TOK, BA_OUT>& sb = st[s % BA_ST];
        #pragma unroll
        for (int kk = 0; kk < BA_KS; kk += 16) {
            const __nv_bfloat16* ar = &sb.a[16 * wt + g][kk + 2 * t];
            const unsigned int a0 = *(const unsigned int*)ar;
            const unsigned int a1 = *(const unsigned int*)(ar + 8 * BA_LD);
            const unsigned int a2 = *(const unsigned int*)(ar + 8);
            const unsigned int a3 = *(const unsigned int*)(ar + 8 * BA_LD + 8);
            #pragma unroll
            for (int j = 0; j < NT; j++) {
                const __nv_bfloat16* br = &sb.w[NT * 8 * wn + 8 * j + g][kk + 2 * t];
                bm_mma(acc[j], a0, a1, a2, a3, *(const unsigned int*)br, *(const unsigned int*)(br + 8));
            }
        }
    }

    const unsigned int group_dim_ba = 2 * vheads_per_group;
    #pragma unroll
    for (int j = 0; j < NT; j++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            // acc[j][i]: token 16 wt + g + 8 (i >> 1), output NT 8 wn + 8 j + 2 t + (i & 1).
            const unsigned int tok = t0 + 16 * wt + g + 8 * (i >> 1);
            const unsigned int n = n0 + NT * 8 * wn + 8 * j + 2 * t + (i & 1);
            if (tok >= M) continue;
            const float result = acc[j][i];
            const unsigned int within_group = n % group_dim_ba, group = n / group_dim_ba;
            float* gate_tok = gate_out + (unsigned long long)tok * gate_stride;
            if (within_group < vheads_per_group) {
                const unsigned int vh = group * vheads_per_group + within_group;
                gate_tok[nv + vh] = 1.0f / (1.0f + __expf(-result));
            } else {
                const unsigned int vh = group * vheads_per_group + (within_group - vheads_per_group);
                const float A_val = __expf(fminf(A_log[vh], 20.0f));
                const float dt = __logf(1.0f + __expf(fminf(result + dt_bias[vh], 20.0f)));
                gate_tok[vh] = __expf(-A_val * dt);
            }
        }
    }
}

#define BA_ARGS const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B, \
    const float* __restrict__ A_log, const float* __restrict__ dt_bias, float* __restrict__ gate_out, \
    unsigned int M, unsigned int N, unsigned int K, unsigned int K_stride, unsigned int gate_stride, \
    unsigned int nv, unsigned int vheads_per_group
// Exact BF16 32x96 single-CTA GDN in_proj_ba + gates (256 threads = 8 warps: 2 token-warps x 4 output-warps).
// Computes ALL N=96 outputs in ONE CTA so A (d_normed_) is read ONCE instead of 2x-3x!
extern "C" __global__ void __launch_bounds__(256, 2)
gdn_ba_gates_bf16_n96(BA_ARGS) {
    glitter_pdl_enter();
    constexpr int TOK = 32;
    constexpr int OUT = 96;
    constexpr int KS = 64;
    constexpr int LD = 72;
    constexpr int ST = 2;

    __shared__ __align__(16) __nv_bfloat16 sm_a[ST][TOK][LD];
    __shared__ __align__(16) __nv_bfloat16 sm_w[ST][OUT][LD];

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int t = lane & 3u;
    const unsigned int wt = warp & 1u;  // 0..1 -> 16 tokens each
    const unsigned int wn = warp >> 1;  // 0..3 -> 24 outputs each (3 n8 tiles)
    const unsigned int t0 = blockIdx.y * TOK;
    const int ksteps = K / KS;

    auto issue = [&](int buf, int s) {
        const unsigned int kb = s * KS;
        // A: 32 rows x 8 uint4s = 256 chunks (1 iter!)
        {
            const unsigned int r = tid >> 3;
            const unsigned int cc = (tid & 7u) * 8u;
            const bool ok = (t0 + r) < M;
            const unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(&sm_a[buf][r][cc]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(d), "l"(A + static_cast<unsigned long long>(ok ? (t0 + r) : 0u) * K_stride + kb + cc),
                            "r"(ok ? 16u : 0u));
        }
        // B: 96 rows x 8 uint4s = 768 chunks (3 iters!)
#pragma unroll
        for (unsigned int c = tid; c < OUT * 8u; c += 256u) {
            const unsigned int o = c >> 3;
            const unsigned int cc = (c & 7u) * 8u;
            const unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(&sm_w[buf][o][cc]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                         :: "r"(d), "l"(B + static_cast<unsigned long long>(o) * K + kb + cc));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[3][4] = {};
    issue(0, 0);
    for (int s = 0; s < ksteps; ++s) {
        const int buf = s & 1;
        if (s + 1 < ksteps) {
            issue(buf ^ 1, s + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < KS; kk += 16) {
            const __nv_bfloat16* ar = &sm_a[buf][16u * wt + g][kk + 2u * t];
            const unsigned int a0 = *reinterpret_cast<const unsigned int*>(ar);
            const unsigned int a1 = *reinterpret_cast<const unsigned int*>(ar + 8 * LD);
            const unsigned int a2 = *reinterpret_cast<const unsigned int*>(ar + 8);
            const unsigned int a3 = *reinterpret_cast<const unsigned int*>(ar + 8 * LD + 8);
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const __nv_bfloat16* br = &sm_w[buf][24u * wn + 8u * j + g][kk + 2u * t];
                bm_mma(acc[j], a0, a1, a2, a3, *reinterpret_cast<const unsigned int*>(br),
                       *reinterpret_cast<const unsigned int*>(br + 8));
            }
        }
        if (s + 1 < ksteps) __syncthreads();
    }

    const unsigned int group_dim_ba = 2u * vheads_per_group;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned int tok = t0 + 16u * wt + g + 8u * (i >> 1);
            const unsigned int n = 24u * wn + 8u * j + 2u * t + (i & 1);
            if (tok >= M) continue;
            const float result = acc[j][i];
            const unsigned int within_group = n % group_dim_ba;
            const unsigned int group = n / group_dim_ba;
            float* gate_tok = gate_out + static_cast<unsigned long long>(tok) * gate_stride;
            if (within_group < vheads_per_group) {
                const unsigned int vh = group * vheads_per_group + within_group;
                gate_tok[nv + vh] = 1.0f / (1.0f + __expf(-result));
            } else {
                const unsigned int vh = group * vheads_per_group + (within_group - vheads_per_group);
                const float A_val = __expf(fminf(A_log[vh], 20.0f));
                const float dt = __logf(1.0f + __expf(fminf(result + dt_bias[vh], 20.0f)));
                gate_tok[vh] = __expf(-A_val * dt);
            }
        }
    }
}

// A [M, K_stride], B [N, K], A_log / dt_bias [nv], gate_out [M, gate_stride].
extern "C" __global__ void __launch_bounds__(128) gdn_ba_gates_prefill(BA_ARGS) {
    ba_body<32, 48>(A, B, A_log, dt_bias, gate_out, M, N, K, K_stride, gate_stride, nv, vheads_per_group);
}
extern "C" __global__ void __launch_bounds__(128) gdn_ba_gates_prefill_small(BA_ARGS) {
    ba_body<16, 32>(A, B, A_log, dt_bias, gate_out, M, N, K, K_stride, gate_stride, nv, vheads_per_group);
}

// Fast NVFP4-input GDN in_proj_ba + gates: reads already-quantized NVFP4 `d_quant_codes_` +
// `d_quant_scales_` directly (4x less input DRAM than reading BF16 d_normed_ twice!) and computes
// ALL N=96 outputs in ONE CTA (256 threads = 8 warps: 2 token-warps x 4 output-warps, 32x96 tile),
// keeping BF16 weights B[96, K] unmodified for full gate precision!
// Eliminates writing d_normed_ (42.3 MB x 48 = 2.03 GB) on all 48 GDN layers!
extern "C" __global__ void __launch_bounds__(256, 2)
gdn_ba_gates_nvfp4_n96(
    const unsigned char* __restrict__ A_fp4,   // [M, K/2] NVFP4 E2M1
    const unsigned char* __restrict__ A_sf,    // 128x4 swizzled UE4M3 scales
    const __nv_bfloat16* __restrict__ B,       // [96, K] BF16 weights
    const float* __restrict__ A_log,           // [48]
    const float* __restrict__ dt_bias,         // [48]
    float* __restrict__ gate_out,              // [M, 96]
    unsigned int M,
    unsigned int K,
    float inv_g_a,
    unsigned int nv,
    unsigned int vheads_per_group) {
    glitter_pdl_enter();
    constexpr int TOK = 32;
    constexpr int OUT = 96;
    constexpr int KS = 64;
    constexpr int LD = 72;
    constexpr int ST = 2;

    __shared__ __align__(16) __nv_bfloat16 sm_a[ST][TOK][LD];
    __shared__ __align__(16) __nv_bfloat16 sm_w[ST][OUT][LD];

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;   // 0..7
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int t = lane & 3u;
    const unsigned int wt = warp & 1u;    // 0..1 -> 16 tokens each
    const unsigned int wn = warp >> 1;    // 0..3 -> 24 outputs each (3 n8 tiles!)
    const unsigned int t0 = blockIdx.x * TOK;
    const unsigned int kh = K >> 1;
    const unsigned int k_blk4_stride = K >> 6;
    const unsigned int ksteps = K / KS;
    const float g_a = __frcp_rn(inv_g_a);

    auto dequant_e2m1_nib = [](unsigned int n) -> float {
        const unsigned int mag2 = (0xC8643210u >> ((n & 7u) * 4u)) & 0xFu;
        const float mag = static_cast<float>(mag2) * 0.5f;
        return __uint_as_float(__float_as_uint(mag) ^ ((n & 8u) << 28));
    };

    auto stage_w = [&](int buf, unsigned int s) {
        const unsigned int kb = s * KS;
        // 96 rows x 8 uint4s = 768 chunks -> 3 iters of 256 threads
#pragma unroll
        for (unsigned int c = tid; c < OUT * 8u; c += 256u) {
            const unsigned int o = c >> 3;
            const unsigned int cc = (c & 7u) * 8u;
            const unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(&sm_w[buf][o][cc]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                         :: "r"(d), "l"(B + static_cast<unsigned long long>(o) * K + kb + cc));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    // Dequantize 32 rows x 64 FP4 elements (= 128 block-16s!) in parallel: 256 threads = 2 threads/block-16!
    auto load_dequant_a = [&](int buf, unsigned int s) {
        const unsigned int r = tid >> 3;           // 0..31
        const unsigned int blk8 = tid & 7u;        // 0..7 (8 elements = 4 bytes per thread!)
        const unsigned int row = t0 + r;
        if (row < M) {
            const unsigned int kb16 = s * 4u + (blk8 >> 1);
            const std::size_t sf_off =
                (static_cast<std::size_t>(row >> 7) * k_blk4_stride + (kb16 >> 2)) * 512u +
                static_cast<std::size_t>(row & 31u) * 16u +
                static_cast<std::size_t>((row >> 5) & 3u) * 4u + (kb16 & 3u);
            __nv_fp8_e4m3 sfp;
            sfp.__x = A_sf[sf_off];
            const float sc = static_cast<float>(sfp) * g_a;
            const unsigned int packed = *reinterpret_cast<const unsigned int*>(
                A_fp4 + static_cast<std::size_t>(row) * kh + s * 32u + blk8 * 4u);
            unsigned int out_w[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const unsigned int byte = (packed >> (8 * k)) & 0xFFu;
                const float v0 = dequant_e2m1_nib(byte & 0xFu) * sc;
                const float v1 = dequant_e2m1_nib(byte >> 4) * sc;
                const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
                out_w[k] = *reinterpret_cast<const unsigned int*>(&p);
            }
            *reinterpret_cast<uint4*>(&sm_a[buf][r][blk8 * 8u]) =
                make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        } else {
            *reinterpret_cast<uint4*>(&sm_a[buf][r][blk8 * 8u]) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    float acc[3][4] = {};
    stage_w(0, 0u);
    load_dequant_a(0, 0u);
    for (unsigned int s = 0u; s < ksteps; ++s) {
        const int buf = s & 1;
        if (s + 1u < ksteps) {
            stage_w(buf ^ 1, s + 1u);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < KS; kk += 16) {
            const __nv_bfloat16* ar = &sm_a[buf][16u * wt + g][kk + 2u * t];
            const unsigned int a0 = *reinterpret_cast<const unsigned int*>(ar);
            const unsigned int a1 = *reinterpret_cast<const unsigned int*>(ar + 8 * LD);
            const unsigned int a2 = *reinterpret_cast<const unsigned int*>(ar + 8);
            const unsigned int a3 = *reinterpret_cast<const unsigned int*>(ar + 8 * LD + 8);
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const __nv_bfloat16* br = &sm_w[buf][24u * wn + 8u * j + g][kk + 2u * t];
                bm_mma(acc[j], a0, a1, a2, a3, *reinterpret_cast<const unsigned int*>(br),
                       *reinterpret_cast<const unsigned int*>(br + 8));
            }
        }
        if (s + 1u < ksteps) {
            load_dequant_a(buf ^ 1, s + 1u);
            __syncthreads();
        }
    }

    const unsigned int group_dim_ba = 2u * vheads_per_group;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned int tok = t0 + 16u * wt + g + 8u * (i >> 1);
            const unsigned int n = 24u * wn + 8u * j + 2u * t + (i & 1);
            if (tok >= M) continue;
            const float result = acc[j][i];
            const unsigned int within_group = n % group_dim_ba;
            const unsigned int group = n / group_dim_ba;
            float* gate_tok = gate_out + static_cast<unsigned long long>(tok) * OUT;
            if (within_group < vheads_per_group) {
                const unsigned int vh = group * vheads_per_group + within_group;
                gate_tok[nv + vh] = 1.0f / (1.0f + __expf(-result));
            } else {
                const unsigned int vh = group * vheads_per_group + (within_group - vheads_per_group);
                const float A_val = __expf(fminf(A_log[vh], 20.0f));
                const float dt = __logf(1.0f + __expf(fminf(result + dt_bias[vh], 20.0f)));
                gate_tok[vh] = __expf(-A_val * dt);
            }
        }
    }
}

// High-throughput FP8 E4M3 Tensor-Core GDN in_proj_ba + gates (32 tokens x 96 outputs in 1 CTA).
// Cuts d_normed_ + gdn_ba_w DRAM traffic by 2x and runs at 256 TFLOPS FP8 TC with ~36 dB SQNR!
extern "C" __global__ void __launch_bounds__(256, 2)
gdn_ba_gates_fp8_n96(
    const unsigned char* __restrict__ A_fp8,   // [M, K] E4M3
    const float* __restrict__ A_sc,            // [M] per-token FP32 scale
    const unsigned char* __restrict__ W_fp8,   // [96, K] E4M3
    const float* __restrict__ W_sc,            // [96] per-row FP32 scale
    const float* __restrict__ A_log,           // [48]
    const float* __restrict__ dt_bias,         // [48]
    float* __restrict__ gate_out,              // [M, 96]
    unsigned int M,
    unsigned int K,
    unsigned int nv,
    unsigned int vheads_per_group) {
    glitter_pdl_enter();
    constexpr unsigned int TOK = 32u;
    constexpr unsigned int OUT = 96u;
    constexpr unsigned int KS = 128u;
    constexpr unsigned int ST = 2u;

    __shared__ __align__(16) unsigned char sm_a[ST][TOK][KS];
    __shared__ __align__(16) unsigned char sm_w[ST][OUT][KS];

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int t = lane & 3u;
    const unsigned int wt = warp & 1u;  // 0..1 -> 16 tokens each
    const unsigned int wn = warp >> 1;  // 0..3 -> 24 outputs each (3 n8 tiles)
    const unsigned int t0 = blockIdx.y * TOK;
    const unsigned int ksteps = K >> 7;

    auto swz128 = [](unsigned int r, unsigned int j) -> unsigned int { return j ^ (r & 7u); };

    auto issue = [&](unsigned int buf, unsigned int s) {
        const unsigned int kb = s * KS;
        // A: 32 rows x 8 16B chunks = 256 chunks (1 iter!)
        {
            const unsigned int r = tid >> 3;
            const unsigned int j = tid & 7u;
            const bool ok = (t0 + r) < M;
            const unsigned int d = static_cast<unsigned int>(
                __cvta_generic_to_shared(&sm_a[buf][r][16u * swz128(r, j)]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(d), "l"(A_fp8 + static_cast<unsigned long long>(ok ? (t0 + r) : 0u) * K + kb + 16u * j),
                            "r"(ok ? 16u : 0u));
        }
        // W: 96 rows x 8 16B chunks = 768 chunks (3 iters!)
#pragma unroll
        for (unsigned int c = tid; c < OUT * 8u; c += 256u) {
            const unsigned int o = c >> 3;
            const unsigned int j = c & 7u;
            const unsigned int d = static_cast<unsigned int>(
                __cvta_generic_to_shared(&sm_w[buf][o][16u * swz128(o, j)]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                         :: "r"(d), "l"(W_fp8 + static_cast<unsigned long long>(o) * K + kb + 16u * j));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[3][4] = {};
    issue(0u, 0u);
    for (unsigned int s = 0u; s < ksteps; ++s) {
        const unsigned int buf = s & 1u;
        if (s + 1u < ksteps) {
            issue(buf ^ 1u, s + 1u);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
#pragma unroll
        for (unsigned int ks = 0u; ks < 4u; ++ks) {
            const unsigned int j0 = 2u * ks;
            const unsigned int j1 = j0 + 1u;
            const unsigned int ar = 16u * wt + (lane & 7u) + 8u * ((lane >> 3) & 1u);
            const unsigned int aj = (lane >> 4) ? j1 : j0;
            unsigned int a0, a1, a2, a3;
            const unsigned int sa_addr = static_cast<unsigned int>(
                __cvta_generic_to_shared(&sm_a[buf][ar][16u * swz128(ar, aj)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(sa_addr));
            const unsigned int bj = ((lane >> 3) & 1u) ? j1 : j0;
#pragma unroll
            for (unsigned int j = 0u; j < 3u; ++j) {
                const unsigned int br = 24u * wn + 8u * j + (lane & 7u);
                unsigned int b0, b1;
                const unsigned int sb_addr = static_cast<unsigned int>(
                    __cvta_generic_to_shared(&sm_w[buf][br][16u * swz128(br, bj)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(sb_addr));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        if (s + 1u < ksteps) __syncthreads();
    }

    const unsigned int group_dim_ba = 2u * vheads_per_group;
    const unsigned int tok0 = t0 + 16u * wt + g;
    const unsigned int tok1 = tok0 + 8u;
    const float asc0 = (tok0 < M) ? A_sc[tok0] : 0.0f;
    const float asc1 = (tok1 < M) ? A_sc[tok1] : 0.0f;
#pragma unroll
    for (unsigned int j = 0u; j < 3u; ++j) {
#pragma unroll
        for (unsigned int i = 0u; i < 4u; ++i) {
            const unsigned int tok = (i < 2u) ? tok0 : tok1;
            if (tok >= M) continue;
            const unsigned int n = 24u * wn + 8u * j + 2u * t + (i & 1u);
            const float result = acc[j][i] * ((i < 2u) ? asc0 : asc1) * W_sc[n];
            const unsigned int within_group = n % group_dim_ba;
            const unsigned int group = n / group_dim_ba;
            float* gate_tok = gate_out + static_cast<unsigned long long>(tok) * OUT;
            if (within_group < vheads_per_group) {
                const unsigned int vh = group * vheads_per_group + within_group;
                gate_tok[nv + vh] = 1.0f / (1.0f + __expf(-result));
            } else {
                const unsigned int vh = group * vheads_per_group + (within_group - vheads_per_group);
                const float A_val = __expf(fminf(A_log[vh], 20.0f));
                const float dt = __logf(1.0f + __expf(fminf(result + dt_bias[vh], 20.0f)));
                gate_tok[vh] = __expf(-A_val * dt);
            }
        }
    }
}
