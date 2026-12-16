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
#include <vector>

namespace glitter::sparkscore {
void nemotron_attention(const void*, const void*, const void*, void*, const int*, const int*,
                        const int*, int, int, int, void*);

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
                     unsigned char* sf, float inv, const U* marks) {
  int r = blockIdx.x, t = threadIdx.x, offset = (marks ? marks[r] : r) * H + t * 8;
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
    int kb = t / 2;
    if (!(t & 1)) sf[((r / 128) * 64 + kb / 4) * 512 + (r % 32) * 16 +
                      ((r / 32) % 4) * 4 + kb % 4] = scale.__x;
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
  void run(int m, void* x, void* xs, B* y, cudaStream_t stream) const {
    const auto* one = static_cast<const float*>(sf);
    const int group = m <= 128 ? 1 : m <= 256 ? 2 : m <= 320 ? 3 : m <= 640 ? 4 : 5;
    bool ok = fp4 ? launch_cublaslt_nvfp4_gemm(x, xs, w, sf, act * scale, y, m, n, k, stream, group)
                  : launch_cublaslt_fp8_gemm(x, w, one, one, act * scale, y, m, n, k, stream, group);
    if (!ok) throw std::runtime_error("Nemotron cuBLASLt failed: " + std::to_string(m) + "x" +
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
  ~Engine() {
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
    check(cudaMemsetAsync(x, 0, 1536 * I, stream));
    check(cudaMemsetAsync(xs, 0, 1536 * I / 16, stream));
    bool tuned[2][4]{};
    for (const auto& l : layers) {
      int i = 0;
      for (const auto* w : {&l.qkv, &l.o, &l.gu, &l.down}) {
        if (!tuned[w->fp4][i]) {
          for (int m : {96, 240, 288, 512, 1536}) w->run(m, x, xs, tmp, stream);
          tuned[w->fp4][i] = true;
        }
        ++i;
      }
    }
    yarn<<<Capacity, 64, 0, stream>>>(rope);
    check(cudaStreamSynchronize(stream));
  }

  bool prepare(const U* doc, int count) {
    if (!count) return false;
    if (!doc || count < 0 || count >= Capacity) throw std::runtime_error("invalid document");
    if (cached.size() == size_t(count) && std::equal(cached.begin(), cached.end(), doc)) return true;
    if (!cache) check(cudaMalloc(&cache, layers.size() * 2 * Capacity * KV * sizeof(B)));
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
    check(cudaMemcpyAsync(dev, host, sizeof(Read), cudaMemcpyHostToDevice, stream));
    int m = (rows + 15) & ~15;
    launch_embed_gather(embed, dev->tokens, hidden, m, H, stream);
    // Physical rows may start at an unaligned document boundary. The
    // workspace includes up to 15 additional output rows for GEMM padding.
    B* context_rows = attn + held * H;
    if (m != rows) check(cudaMemsetAsync(context_rows + rows * H, 0, (m - rows) * H * sizeof(B), stream));
    mark("input");
    B* state = hidden;
    auto normalized = [&](B* add, B* gamma, const Projection& w) {
      if (w.fp4)
        norm<4><<<m, 512, 0, stream>>>(state, add, gamma, x, xs, 1.f / w.act, nullptr);
      else
        norm<8><<<m, 512, 0, stream>>>(state, add, gamma, x, xs, 1.f / w.act, nullptr);
      mark(w.fp4 ? "norm4" : "norm8");
      w.run(m, x, xs, tmp, stream);
      mark(w.n == QKV ? (w.fp4 ? "qkv4" : "qkv8") : (w.fp4 ? "gu4" : "gu8"));
    };
    B* residual = nullptr;
    for (const auto& l : layers) {
      normalized(residual, l.input, l.qkv);
      const auto layer = &l - layers.data();
      B* keys = (build || held) ? cache + layer * 2 * Capacity * KV : k;
      B* values = (build || held) ? keys + Capacity * KV : v;
      split_rope<<<dim3(12, rows), 256, 0, stream>>>(tmp, q + held * H, keys + held * KV,
                                                    values + held * KV, dev->pos, rope);
      mark("rope");
      const bool last = &l == &layers.back();
      if (last && build) {
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        return;
      }
      nemotron_attention(q, keys, values, attn, dev->cu, dev->lens, last ? dev->last : dev->tiles,
                         streams, rows, last ? n : tiles, stream);
      mark("attention");
      if (last) {
        // After the last attention only the decision masks feed the readout.
        // q and attn are dead once the two gathers finish. Padded marks use row zero.
        m = (n + 15) & ~15;
        launch_gather_rows(context_rows, dev->marks, q, m, H, stream);
        launch_gather_rows(hidden, dev->marks, attn, m, H, stream);
        state = attn;
      }
      auto* context = last ? q : context_rows;
      if (l.o.fp4) launch_quant_fp4_swz_tiled(context, x, xs, m, H, 1.f / l.o.act, stream);
      else launch_quant_fp8_static(context, x, m, H, 1.f / l.o.act, stream);
      mark(l.o.fp4 ? "quant4" : "quant8");
      l.o.run(m, x, xs, tmp, stream);
      mark(l.o.fp4 ? "out4" : "out8");
      normalized(tmp, l.post, l.gu);
      if (l.down.fp4)
        launch_silu_mul_quant_fp4_swz_tiled(tmp, x, xs, m, I, 1.f, 1.f / l.down.act, stream);
      else
        swiglu_fp8<<<dim3(I / 2048, m), 256, 0, stream>>>(tmp, x, 1.f / l.down.act);
      mark(l.down.fp4 ? "swiglu4" : "swiglu8");
      l.down.run(m, x, xs, tmp, stream);
      mark(l.down.fp4 ? "down4" : "down8");
      residual = tmp;
    }
    norm<16><<<n, 512, 0, stream>>>(state, residual, final_norm, x, nullptr, 1.f, nullptr);
    launch_gpu_readout_logits(x, codes, dev->branch, dev->code, logits, pairs, H, stream);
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
