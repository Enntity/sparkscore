// SPDX-License-Identifier: Apache-2.0
// Nemotron 3.5 Decision 8B. Architecture and scales from NVIDIA's OpenMDW 1.1
// checkpoint. Ministral3 rotary convention per Transformers (Apache-2.0).
#include "glitter/format.hpp"
#include "kernels_sparkscore.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace glitter::sparkscore {
void nemotron_attention(const void*, const void*, const void*, void*, const int*, const int*,
                        const int*, int, int, int, void*);
void nemotron_attention_fp8(const void*, const float*, const void*, const void*, void*, const int*,
                            const int*, const int*, int, int, void*);
void nemotron_attention_fp8_nvfp4(const void*, const float*, const void*, const void*, void*, void*,
                                  const int*, const int*, const int*, int, int, int, int, float,
                                  void*);

namespace {
using B = __nv_bfloat16;
using U = unsigned;
constexpr int H = 4096, I = 14336, KV = 1024, QKV = H + 2 * KV;
constexpr int Capacity = 32768, Questions = 256, Pairs = 1024;
constexpr int Streams = Questions + 1, Tiles = Capacity / 32 + Streams;

struct Read {
  U tokens[Capacity], pos[Capacity];
  int cu[Streams + 1], lens[Streams], tiles[2 * Tiles], last[2 * Questions];
  U marks[Questions], branch[Pairs], code[Pairs];
};

// YaRN with base 5e6, factor 16, original context 16384, beta 32/1.
// floor/ceil correction dims are 18/33. Equal mscales cancel.
__global__ void yarn(float2* table) {
  int p = blockIdx.x, d = threadIdx.x;
  float ramp = fminf(1.f, fmaxf(0.f, (d - 18.f) / 15.f));
  float freq = powf(5.e6f, -d / 64.f) * (1.f - ramp * (15.f / 16.f));
  float s, c;
  sincosf(p * freq, &s, &c);
  table[p * 64 + d] = make_float2(c, s);
}

__global__ void split_rope(const B* x, B* q, B* k, B* v, const U* pos, const float2* table) {
  int row = blockIdx.y, head = blockIdx.x * 4 + threadIdx.x / 64;
  int col = threadIdx.x % 64;
  int j = head * 128 + col;
  x += row * QKV + j;
  if (j >= H + KV) {
    v += row * KV + j - H - KV;
    // The P*V MMA consumes FP16. Convert once per value instead of
    // redoing the same conversion in every attention tile that uses it.
    auto* values = reinterpret_cast<__half*>(v);
    values[0] = __float2half_rn(float(x[0]));
    values[64] = __float2half_rn(float(x[64]));
    return;
  }
  U p = pos[row];
  float2 cs = table[p * 64 + col];
  float a = float(x[0]), b = float(x[64]);
  float scale = j < H && p >= 16384 ? 1.069314718f : 1.f;
  B* dst = j < H ? q + row * H + j : k + row * KV + j - H;
  dst[0] = B((a * cs.x - b * cs.y) * scale);
  dst[64] = B((a * cs.y + b * cs.x) * scale);
}

__global__ void split_rope_fp8(const B* __restrict__ x, unsigned char* __restrict__ q_fp8,
                               float* __restrict__ q_scale,
                               unsigned char* __restrict__ k_fp8, unsigned char* __restrict__ v_fp8,
                               const U* __restrict__ pos, const float2* __restrict__ table) {
  int row = blockIdx.y;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int head = blockIdx.x * 8 + warp;  // 0..47: 0..31=Q, 32..39=K, 40..47=V
  x += static_cast<size_t>(row) * QKV;

  if (head >= 40) {
    // V head: fixed 16.0x E4M3 scale (eliminates 45% L0 subnormal underflow while covering |V| <= 28!)
    int kvh = head - 40;
    const uint2 v4 = reinterpret_cast<const uint2*>(x + H + KV + kvh * 128)[lane];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v4.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v4.y));
    unsigned short p0, p1;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p0) : "f"(f0.y * 16.f), "f"(f0.x * 16.f));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p1) : "f"(f1.y * 16.f), "f"(f1.x * 16.f));
    reinterpret_cast<unsigned int*>(v_fp8 + static_cast<size_t>(row) * KV + kvh * 128)[lane] =
        static_cast<unsigned int>(p0) | (static_cast<unsigned int>(p1) << 16);
    return;
  }

  U p = pos[row];
  const float2 cs0 = table[p * 64 + 2 * lane];
  const float2 cs1 = table[p * 64 + 2 * lane + 1];
  const int col = head * 128 + 2 * lane;
  const __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(x + col);
  const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(x + col + 64);
  const float2 fa = __bfloat1622float2(a2);
  const float2 fb = __bfloat1622float2(b2);
  const float scale = (head < 32 && p >= 16384) ? 1.069314718f : 1.f;
  const float r0 = (fa.x * cs0.x - fb.x * cs0.y) * scale;
  const float r1 = (fa.y * cs1.x - fb.y * cs1.y) * scale;
  const float r2 = (fa.x * cs0.y + fb.x * cs0.x) * scale;
  const float r3 = (fa.y * cs1.y + fb.y * cs1.x) * scale;

  if (head < 32) {
    // Q head: per-row dynamic E4M3 quantization (folds inv_sqrt_128 * log2(e) / 448 into q_scale!)
    float amax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float inv_q = (amax > 0.f) ? (448.f / amax) : 0.f;
    unsigned short p0, p1;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p0) : "f"(r1 * inv_q), "f"(r0 * inv_q));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p1) : "f"(r3 * inv_q), "f"(r2 * inv_q));
    unsigned char* dst = q_fp8 + static_cast<size_t>(row) * H + head * 128 + 2 * lane;
    *reinterpret_cast<unsigned short*>(dst) = p0;
    *reinterpret_cast<unsigned short*>(dst + 64) = p1;
    if (lane == 0) {
      // K_fp8 is scaled by 8.0x, so fold 1/8 into q_scale!
      constexpr float kQFactor = (1.f / (8.f * 448.f)) * 0.08838834765f * 1.4426950408889634f;
      q_scale[static_cast<size_t>(row) * 32 + head] = amax * kQFactor;
    }
  } else {
    // K head: fixed 8.0x E4M3 scale (eliminates subnormal underflow while covering |K| <= 56!)
    int kvh = head - 32;
    unsigned short p0, p1;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p0) : "f"(r1 * 8.f), "f"(r0 * 8.f));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p1) : "f"(r3 * 8.f), "f"(r2 * 8.f));
    unsigned char* dst = k_fp8 + static_cast<size_t>(row) * KV + kvh * 128 + 2 * lane;
    *reinterpret_cast<unsigned short*>(dst) = p0;
    *reinterpret_cast<unsigned short*>(dst + 64) = p1;
  }
}

__device__ float warp_sum(float x) {
#pragma unroll
  for (int n = 16; n; n >>= 1) x += __shfl_xor_sync(0xffffffff, x, n);
  return x;
}

__device__ void fp8_store(const float* x, unsigned char* dst, float inv) {
  unsigned long long bits = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    bits |= static_cast<unsigned long long>(__nv_fp8_e4m3(x[i] * inv).__x) << (8 * i);
  *reinterpret_cast<unsigned long long*>(dst) = bits;
}

// One CTA per row. Keep the residual in registers through the reduction,
// then write the input of the next GEMM directly in its tensor-core layout.
template<int Bits>
__global__ void norm(B* hidden, const B* add, const B* weight, unsigned char* out,
                     unsigned char* sf, float inv, const U* marks, int valid_rows = 0) {
  int r = blockIdx.x, t = threadIdx.x;
  if constexpr (Bits == 4) {
    if (valid_rows > 0 && r >= valid_rows) {
      if ((t & 7) == 0) {
        int kb = t / 2;
        *reinterpret_cast<U*>(sf + ((r / 128) * 64 + kb / 4) * 512 + (r % 32) * 16 +
                              ((r / 32) % 4) * 4) = 0u;
      }
      return;
    }
  }
  int offset = (marks ? marks[r] : r) * H + t * 8;
  uint4 data = reinterpret_cast<uint4*>(hidden + offset)[0];
  auto* h = reinterpret_cast<B*>(&data);
  uint4 w = reinterpret_cast<const uint4*>(weight)[t];
  auto* gamma = reinterpret_cast<B*>(&w);
  if (add) {
    uint4 extra = reinterpret_cast<const uint4*>(add + offset)[0];
    auto* delta = reinterpret_cast<B*>(&extra);
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = B(float(h[i]) + float(delta[i]));
    reinterpret_cast<uint4*>(hidden + offset)[0] = data;
  }
  float ss = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += float(h[i]) * float(h[i]);
  __shared__ float sums[16];
  ss = warp_sum(ss);
  if ((t & 31) == 0) sums[t / 32] = ss;
  __syncthreads();
  float rms = rsqrtf(warp_sum((t & 31) < 16 ? sums[t & 31] : 0.f) / H + 1.e-5f);
  float x[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] = float(B(float(h[i]) * rms * float(gamma[i])));
  if constexpr (Bits == 16) {
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = B(x[i]);
    reinterpret_cast<uint4*>(out)[r * 512 + t] = data;
  } else if constexpr (Bits == 8) {
    fp8_store(x, out + r * H + t * 8, inv);
  } else {
    float amax = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(x[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    __nv_fp8_e4m3 scale(amax * (inv / 6.f));
    const U s0 = static_cast<U>(scale.__x);
    const U s1 = __shfl_down_sync(0xffffffffu, s0, 2);
    const U s2 = __shfl_down_sync(0xffffffffu, s0, 4);
    const U s3 = __shfl_down_sync(0xffffffffu, s0, 6);
    if ((t & 7) == 0) {
      const int kb = t >> 1;
      const U sw = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
      *reinterpret_cast<U*>(sf + ((r / 128) * 64 + kb / 4) * 512 + (r % 32) * 16 +
                            ((r / 32) % 4) * 4) = sw;
    }
    float mul = float(scale) > 0 ? inv / float(scale) : 0.f;
    U packed = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      U pair;
      asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
          : "=r"(pair) : "f"(x[2*i] * mul), "f"(x[2*i+1] * mul));
      packed |= pair << (8 * i);
    }
    reinterpret_cast<U*>(out)[r * 512 + t] = packed;
  }
}

__global__ void swiglu_fp8(const B* gu, unsigned char* out, float inv) {
  int r = blockIdx.y, col = (blockIdx.x * 256 + threadIdx.x) * 8;
  gu += r * 2 * I + col;
  uint4 g = *reinterpret_cast<const uint4*>(gu);
  uint4 u = *reinterpret_cast<const uint4*>(gu + I);
  float x[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float gate = float(reinterpret_cast<B*>(&g)[i]);
    x[i] = gate * float(reinterpret_cast<B*>(&u)[i]) / (1.f + __expf(-gate));
  }
  fp8_store(x, out + r * I + col, inv);
}

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Projection {
  void *w, *sf;
  int k, n;
  bool fp4;
  float act, scale;
  void run(int m_actual, int m_gemm, void* x, void* xs, B* y, cudaStream_t stream,
           float beta = 0.f, int ws_max_m = 65536) const {
    if (fp4 && m_actual <= ws_max_m && (n & 127) == 0 && (k & 127) == 0) {
      launch_w4a4_ws_smallm_bf16(x, xs, w, sf, y, m_actual, n, k, act * scale, beta, stream);
      return;
    }
    const auto* one = static_cast<const float*>(sf);
    const int group = m_gemm <= 128 ? 1 : m_gemm <= 256 ? 2 : m_gemm <= 320 ? 3 : m_gemm <= 640 ? 4 : 5;
    bool ok = fp4 ? launch_cublaslt_nvfp4_gemm(x, xs, w, sf, act * scale, y, m_gemm, n, k, stream,
                                               group, beta)
                  : launch_cublaslt_fp8_gemm(x, w, one, one, act * scale, y, m_gemm, n, k, stream,
                                             group, beta);
    if (!ok) throw std::runtime_error("Nemotron cuBLASLt failed: " + std::to_string(m_gemm) + "x" +
                                       std::to_string(n) + "x" + std::to_string(k));
  }
};
struct Layer {
  B *input, *post;
  Projection qkv, o, gu, down;
};

// Opt-in events bracket each stage, with just one synchronization for the read.
struct Trace {
  std::array<cudaEvent_t, 400> events{};
  std::array<const char*, 400> names{};
  int count = 0;
  bool enabled = std::getenv("SPARKSCORE_NEMOTRON_PROFILE") != nullptr;
  ~Trace() {
    for (auto event : events) if (event) cudaEventDestroy(event);
  }
  void mark(const char* name, cudaStream_t stream) {
    if (!enabled) return;
    if (!events.at(count)) check(cudaEventCreate(&events[count]));
    names[count] = name;
    check(cudaEventRecord(events[count++], stream));
  }
  void report(int rows, int padded) {
    if (!enabled) return;
    for (int i = 1; i < count; ++i) {
      float ms = 0;
      check(cudaEventElapsedTime(&ms, events[i-1], events[i]));
      std::fprintf(stderr, "nemotron-stage,%d,%d,%d,%s,%.6f\n", rows, padded, i, names[i], ms);
    }
  }
};

struct GraphKey {
  int m_b, tiles_b, n_b, pairs_b, streams;
  bool operator==(const GraphKey& o) const {
    return m_b == o.m_b && tiles_b == o.tiles_b && n_b == o.n_b && pairs_b == o.pairs_b &&
           streams == o.streams;
  }
};
struct GraphKeyHash {
  size_t operator()(const GraphKey& k) const {
    size_t h = static_cast<size_t>(k.m_b);
    h = h * 1315423911u + static_cast<size_t>(k.tiles_b);
    h = h * 1315423911u + static_cast<size_t>(k.n_b);
    h = h * 1315423911u + static_cast<size_t>(k.pairs_b);
    h = h * 1315423911u + static_cast<size_t>(k.streams);
    return h;
  }
};

struct Engine {
  Trace trace;
  cudaStream_t stream{};
  std::byte *slab{}, *workspace{};
  Read *host{}, *dev{};
  float *codes{}, *logits{};
  float2* rope{};
  B *embed{}, *final_norm{}, *hidden{}, *q{}, *k{}, *v{}, *tmp{}, *attn{};
  unsigned char *x{}, *xs{};
  std::array<Layer, 34> layers{};
  // One resident document. K/V of the document stay in the first rows of
  // each layer. A ticket writes only the remaining rows. Q and attention
  // are scratch space and use the same physical row numbers as the K/V.
  B* cache{};
  std::vector<U> cached;
  // Bucketed CUDA Graph cache for small/medium-M reads (eliminates ~240 host launches per call).
  std::unordered_map<GraphKey, cudaGraphExec_t, GraphKeyHash> graphs;
  std::unordered_map<GraphKey, int, GraphKeyHash> graph_seen;
  ~Engine() {
    for (auto& kv : graphs) {
      if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    if (stream) cudaStreamDestroy(stream);
    if (cache) cudaFree(cache);
    if (workspace) cudaFree(workspace);
    if (slab) cudaFree(slab);
    if (host) cudaFreeHost(host);
  }

  void load(const char* path) {
    GlitFile file;
    std::string error;
    if (!file.open(path, &error)) throw std::runtime_error(error);
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaMalloc(&slab, file.payload_bytes()));
    if (!file.load_payload_into(slab, true, &error)) throw std::runtime_error(error);
    auto tensor = [&](const std::string& key, DType dtype, size_t bytes) {
      const auto* t = file.find(key);
      if (!t || t->dtype != dtype || t->byte_size != bytes ||
          t->rel_offset > file.payload_bytes() || bytes > file.payload_bytes() - t->rel_offset)
        throw std::runtime_error("invalid Nemotron tensor " + key);
      return slab + t->rel_offset;
    };
    auto bf = [&](const std::string& key, size_t n) {
      return reinterpret_cast<B*>(tensor(key, DType::BF16, 2 * n));
    };
    embed = bf("embed", 131072 * H);
    final_norm = bf("norm", H);
    codes = reinterpret_cast<float*>(tensor("codes", DType::F32, 256 * H * 4));
    for (int i = 0; i < 34; ++i) {
      std::string p = "l" + std::to_string(i) + ".";
      auto proj = [&](std::string key, int kdim, int n) {
        key = p + key;
        auto* t = file.find(key);
        bool fp4 = t && t->dtype == DType::NVFP4_E2M1;
        void* w = tensor(key, fp4 ? DType::NVFP4_E2M1 : DType::FP8_E4M3, kdim * n / (fp4 ? 2 : 1));
        void* sf = tensor(key + ".sf", fp4 ? DType::FP8_E4M3 : DType::F32, fp4 ? kdim * n / 16 : 4);
        return Projection{w, sf, kdim, n, fp4, file.find(key + ".sf")->tensor_scale, t->tensor_scale};
      };
      layers[i] = {bf(p + "in", H), bf(p + "post", H), proj("qkv", H, QKV),
                   proj("o", H, H), proj("gu", H, 2 * I), proj("down", I, H)};
    }
    // A single high-water workspace. All sizes are multiples of 256 bytes.
    constexpr size_t bytes = size_t(Capacity) * (2 * (3 * H + 2 * KV + 2 * I) + I + I / 16 +
                                                 64 * sizeof(float2)) + Pairs * 4 + sizeof(Read) + 15 * H * sizeof(B);
    check(cudaMalloc(&workspace, bytes));
    check(cudaMemsetAsync(workspace, 0, bytes, stream));
    auto* ptr = workspace;
    auto take = [&](auto*& dst, size_t n) {
      dst = reinterpret_cast<std::remove_reference_t<decltype(dst)>>(ptr);
      ptr += n * sizeof(*dst);
    };
    take(hidden, Capacity * H);
    take(q, Capacity * H);
    take(k, Capacity * KV);
    take(v, Capacity * KV);
    take(attn, (Capacity + 15) * H);
    take(tmp, Capacity * 2 * I);
    take(x, Capacity * I);
    take(xs, Capacity * I / 16);
    take(rope, Capacity * 64);
    take(logits, Pairs);
    take(dev, 1);
    check(cudaMallocHost(&host, sizeof(Read)));
    *host = {};
    // Warm one projection per precision and shape for each tuning group.
    // A long first request must not pick the kernel used for every small one.
    check(cudaMemsetAsync(x, 0, 4096 * I, stream));
    check(cudaMemsetAsync(xs, 0, 4096 * I / 16, stream));
    bool tuned[2][4]{};
    for (const auto& l : layers) {
      int i = 0;
      for (const auto* w : {&l.qkv, &l.o, &l.gu, &l.down}) {
        if (!tuned[w->fp4][i]) {
          for (int m : {4096, 512, 288, 240, 96}) {
            w->run(m, m, x, xs, tmp, stream, 0.f, 0);
            if (w->n == H) w->run(m, m, x, xs, tmp, stream, 1.f, 0);
          }
          tuned[w->fp4][i] = true;
        }
        ++i;
      }
    }
    // Warm fused GU TMA descriptors & kernel so the first real request pays 0 JIT/descriptor cost.
    if (layers[0].gu.fp4 && layers[0].down.fp4) {
      const size_t q_bytes = ((size_t(288) * (I / 2)) + 255) & ~size_t(255);
      launch_w4a4_fused_gu_silu_nvfp4(x, xs, layers[0].gu.w, layers[0].gu.sf, tmp,
                                      reinterpret_cast<unsigned char*>(tmp) + q_bytes, 288, I, H,
                                      1.f, 1.f, 1.f, stream);
    }
    yarn<<<Capacity, 64, 0, stream>>>(rope);
    check(cudaStreamSynchronize(stream));
  }

  bool prepare(const U* doc, int count) {
    if (!count) return false;
    if (!doc || count < 0 || count >= Capacity) throw std::runtime_error("invalid document");
    if (cached.size() == size_t(count) && std::equal(cached.begin(), cached.end(), doc)) return true;
    const bool use_fp8_attn = (std::getenv("SPARKSCORE_BF16_ATTN") == nullptr);
    const size_t elem_bytes = use_fp8_attn ? 1u : sizeof(B);
    if (!cache) check(cudaMalloc(&cache, layers.size() * 2 * Capacity * KV * elem_bytes));
    cached.clear();
    run(doc, count, count, nullptr, nullptr, 0, nullptr, 0);
    cached.assign(doc, doc + count);
    return false;
  }

  void run(const U* ids, int rows, int prefix, const U* sizes, const U* counts, int n, float* output,
           int held) {
    const bool build = !output;
    if (n < (build ? 0 : 1) || n > Questions || rows < 1 || rows > Capacity - held ||
        prefix < 0 || (build ? prefix != rows : prefix >= rows))
      throw std::runtime_error("invalid Nemotron read");
    int streams = 0, tiles = 0, pairs = 0, cursor = 0;
    host->cu[0] = held;
    auto append = [&](int len, int offset) {
      host->lens[streams] = len + offset;
      for (int t = 0; t < len; ++t) host->pos[cursor++] = offset + t;
      for (int t = 0; t * 32 < len; ++t) {
        host->tiles[2 * tiles] = streams;
        host->tiles[2 * tiles + 1] = t;
        ++tiles;
      }
      host->cu[++streams] = held + cursor;
    };
    if (prefix) append(prefix, held);
    for (int i = 0; i < n; ++i) {
      if (!sizes[i] || sizes[i] > U(rows - cursor) || !counts[i] || counts[i] > 256 ||
          counts[i] > U(Pairs - pairs)) throw std::runtime_error("invalid Nemotron branch");
      append(sizes[i], held + prefix);
      host->marks[i] = cursor - 1;
      host->last[2 * i] = streams - 1;
      host->last[2 * i + 1] = (sizes[i] - 1) / 32;
      if (ids[cursor - 1] != 100) throw std::runtime_error("missing decision mask");
      for (U j = 0; j < counts[i]; ++j) {
        host->branch[pairs] = i;
        host->code[pairs++] = j;
      }
    }
    if (cursor != rows || *std::max_element(ids, ids + rows) >= 131072)
      throw std::runtime_error("invalid Nemotron token IDs");
    std::fill(host->marks + n, host->marks + ((n + 15) & ~15), 0u);
    std::copy_n(ids, rows, host->tokens);
    trace.count = 0;
    auto mark = [&](const char* op) { trace.mark(op, stream); };
    mark("start");

    const bool use_fused_gu = (std::getenv("SPARKSCORE_NO_FUSED_GU") == nullptr);
    const bool use_fp8_attn = (std::getenv("SPARKSCORE_BF16_ATTN") == nullptr);
    const bool use_beta1 = (std::getenv("SPARKSCORE_BETA0") == nullptr);
    const bool use_graph = !build && held == 0 && !trace.enabled && use_fp8_attn &&
                           rows <= 1024 && n <= 16 && pairs <= 64 &&
                           (std::getenv("SPARKSCORE_NO_GRAPH") == nullptr);
    const int ws_max_m = []() -> int {
      const char* e = std::getenv("SPARKSCORE_WS_MAX_M");
      return e ? std::atoi(e) : 0;
    }();

    int run_rows = rows;
    int run_tiles = tiles;
    int run_n = n;
    int run_pairs = pairs;
    GraphKey gkey{};
    if (use_graph) {
      run_rows = (rows <= 384) ? ((rows + 15) & ~15) : ((rows + 31) & ~31);
      run_tiles = (tiles + 1) & ~1;
      run_n = (n == 1) ? 1 : 16;
      run_pairs = (pairs <= 8) ? 8 : ((pairs <= 32) ? 32 : 64);
      // Zero-pad tokens, pos, marks, branch/code, and mark extra tiles/last with invalid stream_id!
      if (run_rows > rows) {
        std::fill(host->tokens + rows, host->tokens + run_rows, 0u);
        std::fill(host->pos + rows, host->pos + run_rows, 0u);
      }
      for (int t = tiles; t < run_tiles; ++t) {
        host->tiles[2 * t] = streams;
        host->tiles[2 * t + 1] = 0;
      }
      for (int i = n; i < run_n; ++i) {
        host->last[2 * i] = streams;
        host->last[2 * i + 1] = 0;
      }
      for (int p = pairs; p < run_pairs; ++p) {
        host->branch[p] = 0u;
        host->code[p] = 0u;
      }
      gkey = GraphKey{run_rows, run_tiles, run_n, run_pairs, streams};
    }

    // Copy only the active slices of Read to device (saves ~270 KB H2D on small M!).
    if (rows <= 4096) {
      const int n_tok_copy = use_graph ? run_rows : rows;
      check(cudaMemcpyAsync(dev->tokens, host->tokens, n_tok_copy * sizeof(U), cudaMemcpyHostToDevice, stream));
      check(cudaMemcpyAsync(dev->pos, host->pos, n_tok_copy * sizeof(U), cudaMemcpyHostToDevice, stream));
      check(cudaMemcpyAsync(dev->cu, host->cu, (streams + 1) * sizeof(int), cudaMemcpyHostToDevice, stream));
      check(cudaMemcpyAsync(dev->lens, host->lens, streams * sizeof(int), cudaMemcpyHostToDevice, stream));
      check(cudaMemcpyAsync(dev->tiles, host->tiles, 2 * run_tiles * sizeof(int), cudaMemcpyHostToDevice, stream));
      if (!build) {
        check(cudaMemcpyAsync(dev->last, host->last, 2 * run_n * sizeof(int), cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(dev->marks, host->marks, ((run_n + 15) & ~15) * sizeof(U), cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(dev->branch, host->branch, run_pairs * sizeof(U), cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(dev->code, host->code, run_pairs * sizeof(U), cudaMemcpyHostToDevice, stream));
      }
    } else {
      check(cudaMemcpyAsync(dev, host, sizeof(Read), cudaMemcpyHostToDevice, stream));
    }

    // Fast path: replay cached CUDA Graph!
    if (use_graph) {
      auto git = graphs.find(gkey);
      if (git != graphs.end()) {
        check(cudaGraphLaunch(git->second, stream));
        check(cudaMemcpyAsync(output, logits, pairs * sizeof(float), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        return;
      }
    }

    auto emit_body = [&](int body_rows, int body_tiles, int body_n, int body_pairs) {
      int cur_rows = body_rows;
      int m = (cur_rows + 15) & ~15;
      launch_embed_gather(embed, dev->tokens, hidden, m, H, stream);
      // Physical rows may start at an unaligned document boundary. The
      // workspace includes up to 15 additional output rows for GEMM padding.
      B* context_rows = attn + held * H;
      if (m != cur_rows) check(cudaMemsetAsync(context_rows + cur_rows * H, 0, (m - cur_rows) * H * sizeof(B), stream));
      mark("input");
      B* state = hidden;
      auto norm_only = [&](B* add, B* gamma, const Projection& w) {
        if (w.fp4) {
          int m128 = (cur_rows + 127) & ~127;
          norm<4><<<m128, 512, 0, stream>>>(state, add, gamma, x, xs, 1.f / w.act, nullptr, cur_rows);
        } else {
          norm<8><<<m, 512, 0, stream>>>(state, add, gamma, x, xs, 1.f / w.act, nullptr);
        }
        mark(w.fp4 ? "norm4" : "norm8");
      };
      auto normalized = [&](B* add, B* gamma, const Projection& w) {
        norm_only(add, gamma, w);
        w.run(cur_rows, m, x, xs, tmp, stream, 0.f, ws_max_m);
        mark(w.n == QKV ? (w.fp4 ? "qkv4" : "qkv8") : (w.fp4 ? "gu4" : "gu8"));
      };
      B* residual = nullptr;
      for (const auto& l : layers) {
        normalized(residual, l.input, l.qkv);
        const auto layer = &l - layers.data();
        const bool last = &l == &layers.back();
        const bool attn_fused_fp4 =
            use_fp8_attn && !last && l.o.fp4 && (std::getenv("SPARKSCORE_NO_FUSED_ATTN_Q4") == nullptr);
        if (use_fp8_attn) {
          // Pack FP8 K (Capacity*KV bytes) + V (Capacity*KV bytes) into half-size cache (2.12 GiB!),
          // and Q_fp8 + Q_scale into q!
          auto* q_fp8 = reinterpret_cast<unsigned char*>(q);
          auto* q_sc = reinterpret_cast<float*>(q_fp8 + size_t(Capacity) * H);
          auto* cache_u8 = reinterpret_cast<unsigned char*>(cache);
          auto* k_fp8 = (build || held) ? (cache_u8 + layer * 2 * size_t(Capacity) * KV)
                                        : reinterpret_cast<unsigned char*>(k);
          auto* v_fp8 = (build || held) ? (k_fp8 + size_t(Capacity) * KV)
                                        : reinterpret_cast<unsigned char*>(v);
          split_rope_fp8<<<dim3(6, body_rows), 256, 0, stream>>>(
              tmp, q_fp8 + size_t(held) * H, q_sc + size_t(held) * 32,
              k_fp8 + size_t(held) * KV, v_fp8 + size_t(held) * KV, dev->pos, rope);
          mark("rope");
          if (last && build) return;
          if (attn_fused_fp4) {
            nemotron_attention_fp8_nvfp4(q_fp8, q_sc, k_fp8, v_fp8, x, xs, dev->cu, dev->lens,
                                         dev->tiles, streams, body_tiles, held, cur_rows, 1.f / l.o.act,
                                         stream);
          } else {
            nemotron_attention_fp8(q_fp8, q_sc, k_fp8, v_fp8, attn, dev->cu, dev->lens,
                                   last ? dev->last : dev->tiles, streams, last ? body_n : body_tiles, stream);
          }
          mark("attention");
        } else {
          B* keys = (build || held) ? cache + layer * 2 * Capacity * KV : k;
          B* values = (build || held) ? keys + Capacity * KV : v;
          split_rope<<<dim3(12, body_rows), 256, 0, stream>>>(tmp, q + held * H, keys + held * KV,
                                                             values + held * KV, dev->pos, rope);
          mark("rope");
          if (last && build) return;
          nemotron_attention(q, keys, values, attn, dev->cu, dev->lens, last ? dev->last : dev->tiles,
                             streams, body_rows, last ? body_n : body_tiles, stream);
          mark("attention");
        }
        if (last) {
          // After the last attention only the decision masks feed the readout.
          // q and attn are dead once the two gathers finish. Padded marks use row zero.
          cur_rows = body_n;
          m = (cur_rows + 15) & ~15;
          launch_gather_rows(context_rows, dev->marks, q, m, H, stream);
          launch_gather_rows(hidden, dev->marks, attn, m, H, stream);
          state = attn;
        }
        if (!attn_fused_fp4) {
          auto* context = last ? q : context_rows;
          if (l.o.fp4) launch_quant_fp4_swz_tiled(context, x, xs, cur_rows, H, 1.f / l.o.act, stream);
          else launch_quant_fp8_static(context, x, cur_rows, H, 1.f / l.o.act, stream);
          mark(l.o.fp4 ? "quant4" : "quant8");
        }
        B* res_buf = tmp + size_t(I) * size_t(m);
        l.o.run(cur_rows, m, x, xs, use_beta1 ? state : res_buf, stream, use_beta1 ? 1.f : 0.f, ws_max_m);
        mark(l.o.fp4 ? "out4" : "out8");
        if (use_fused_gu && l.gu.fp4 && l.down.fp4) {
          norm_only(use_beta1 ? nullptr : res_buf, l.post, l.gu);
          const size_t q_bytes = ((size_t(m) * (I / 2)) + 255) & ~size_t(255);
          void* gu_q = tmp;
          void* gu_s = reinterpret_cast<unsigned char*>(tmp) + q_bytes;
          const float gu_alpha = l.gu.act * l.gu.scale;
          launch_w4a4_fused_gu_silu_nvfp4(x, xs, l.gu.w, l.gu.sf, gu_q, gu_s, cur_rows, I, H,
                                          gu_alpha, gu_alpha, 1.f / l.down.act, stream);
          mark("gu4_fused");
          l.down.run(cur_rows, m, gu_q, gu_s, use_beta1 ? state : res_buf, stream, use_beta1 ? 1.f : 0.f, ws_max_m);
          mark("down4");
        } else {
          normalized(use_beta1 ? nullptr : res_buf, l.post, l.gu);
          if (l.down.fp4)
            launch_silu_mul_quant_fp4_swz_tiled(tmp, x, xs, cur_rows, I, 1.f, 1.f / l.down.act, stream);
          else
            swiglu_fp8<<<dim3(I / 2048, cur_rows), 256, 0, stream>>>(tmp, x, 1.f / l.down.act);
          mark(l.down.fp4 ? "swiglu4" : "swiglu8");
          l.down.run(cur_rows, m, x, xs, use_beta1 ? state : res_buf, stream, use_beta1 ? 1.f : 0.f, ws_max_m);
          mark("down4");
        }
        residual = use_beta1 ? nullptr : res_buf;
      }
      norm<16><<<body_n, 512, 0, stream>>>(state, residual, final_norm, x, nullptr, 1.f, nullptr);
      launch_gpu_readout_logits(x, codes, dev->branch, dev->code, logits, body_pairs, H, stream);
    };

    // On 2nd encounter of a bucket (after cuBLASLt heuristics & TMA maps are cached), capture graph!
    if (use_graph && graphs.size() < 128 && graph_seen[gkey] >= 1) {
      cudaGraph_t g = nullptr;
      if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
        bool cap_ok = true;
        try {
          emit_body(run_rows, run_tiles, run_n, run_pairs);
        } catch (...) {
          cap_ok = false;
        }
        if (cudaStreamEndCapture(stream, &g) == cudaSuccess && cap_ok && g != nullptr) {
          cudaGraphExec_t exec = nullptr;
          if (cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
            graphs.emplace(gkey, exec);
            cudaGraphDestroy(g);
            check(cudaGraphLaunch(exec, stream));
            check(cudaMemcpyAsync(output, logits, pairs * sizeof(float), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            return;
          }
        }
        if (g) cudaGraphDestroy(g);
        cudaGetLastError();  // clear any capture error and fall through to eager
      }
    }

    if (use_graph) ++graph_seen[gkey];
    emit_body(run_rows, run_tiles, run_n, run_pairs);
    if (build) {
      check(cudaGetLastError());
      check(cudaStreamSynchronize(stream));
      return;
    }
    check(cudaGetLastError());
    check(cudaMemcpyAsync(output, logits, pairs * sizeof(float), cudaMemcpyDeviceToHost, stream));
    mark("readout");
    check(cudaStreamSynchronize(stream));
    trace.report(rows, (rows + 15) & ~15);
  }
};

std::unique_ptr<Engine> engine;
thread_local std::string error;
}  // namespace

// One engine per process. The in-process HTTP backend serializes GPU calls.
extern "C" __attribute__((visibility("default"))) const char* nemotron_load(const char* path) {
  try {
    auto candidate = std::make_unique<Engine>();
    candidate->load(path);
    engine = std::move(candidate);
    return nullptr;
  } catch (const std::exception& e) {
    error = e.what();
    return error.c_str();
  }
}

extern "C" __attribute__((visibility("default"))) const char* nemotron_score(
    const U* ids, int rows, int prefix, const U* sizes, const U* counts, int n, float* output,
    const U* doc, int held, int* hit) {
  try {
    if (!engine) return "Nemotron not loaded";
    if (!output || !hit) throw std::runtime_error("missing Nemotron output");
    *hit = engine->prepare(doc, held);
    engine->run(ids, rows, prefix, sizes, counts, n, output, held);
    return nullptr;
  } catch (const std::exception& e) {
    if (engine) cudaStreamSynchronize(engine->stream);
    error = e.what();
    return error.c_str();
  }
}
}  // namespace glitter::sparkscore
