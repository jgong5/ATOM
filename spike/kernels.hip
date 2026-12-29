// vLLM v0.35.0's reshape_and_cache_kernel (csrc/cache_kernels.cu), and copies that change one thing each.
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include "csrc/quantization/vectorization_utils.cuh"
// run.sh cuts these two files from vLLM's source: the kernel as it is, and with x == 8 told to the compiler.
enum class Fp8KVCacheDataType { kAuto };
namespace fp8 {
template <typename Out, typename In, Fp8KVCacheDataType>
__device__ Out scaled_convert(In, float);
}
namespace vllm {
#include "source.inc"
}
namespace known {
using namespace vllm;
#include "known.inc"
}
struct alignas(16) Vec { short v[8]; };
enum { COPY, K_ONLY, V_VECTOR, SPLIT, EMPTY, SLED, V_WORD, WHERE, SOURCE, KNOWN };

// V's three strides are arguments, so a scattered and a contiguous V run the same code.
template <int KIND>
__global__ void write(const short* __restrict__ key, const short* __restrict__ value, short* __restrict__ kc,
                      short* __restrict__ vc, const int64_t* __restrict__ slots, int heads, int head, int block,
                      int v_item, int v_value, int v_token, int parts, int64_t* where) {
  const int64_t token = KIND == SPLIT ? blockIdx.x / parts : blockIdx.x;
  const int64_t slot = slots[token];
  if (slot < 0) return;
  const int64_t b = slot / block, at = slot % block;
  const int per = head / 8;
  const int item = threadIdx.x + (KIND == SPLIT ? blockIdx.x % parts * blockDim.x : 0);
  if (item >= heads * per) return;
  const int h = item / per, j = item % per;
  const int64_t src = token * heads * head + h * head + j * 8, base = (b * heads + h) * head * block;
  if (KIND == WHERE) {  // the die, and the shader engine (bits 5-7) and unit the token ran on
    int unit, die;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID, 8, 8)\n s_getreg_b32 %1, hwreg(HW_REG_XCC_ID, 0, 4)" : "=s"(unit), "=s"(die));
    if (item == 0) where[token] = die * 256 + unit;
  }
  *(Vec*)(kc + base + j * block * 8 + at * 8) = *(const Vec*)(key + src);
  if (KIND == K_ONLY) return;
  if (KIND == V_VECTOR) {
    *(Vec*)(vc + base + j * block * 8 + at * 8) = *(const Vec*)(value + src);
    return;
  }
  short* dst = vc + base + j * v_item + at * v_token;
  if (KIND == V_WORD) {  // as many stores, to the same lines, of 4 B each
#pragma unroll
    for (int i = 0; i < 8; i++) *(int*)((uintptr_t)(dst + i * v_value) & ~(uintptr_t)3) = value[src + i];
    return;
  }
#pragma unroll
  for (int i = 0; i < 8; i++) dst[i * v_value] = value[src + i];
}

__global__ void empty() {}

// 120 KB of code, more than an instruction cache holds; also reads the core clock against the 100 MHz one.
__global__ void sled(int loops, int64_t* out) {
  const int64_t c = __builtin_readcyclecounter(), r = __builtin_amdgcn_s_memrealtime();
  for (int i = 0; i < loops; i++) asm volatile(".rept 30000\n s_nop 0\n .endr");
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    out[0] = __builtin_readcyclecounter() - c;
    out[1] = __builtin_amdgcn_s_memrealtime() - r;
  }
}

extern "C" int launch(int kind, int64_t* out, void* key, void* value, void* kc, void* vc, void* slots, int n, int heads,
                      int head, int block, int v_item, int v_value, int v_token) {
  const int items = heads * head / 8, parts = (items + 63) / 64;
#define GO(K, G, B)                                                                                                  \
  write<K><<<G, B>>>((short*)key, (short*)value, (short*)kc, (short*)vc, (int64_t*)slots, heads, head, block, \
                           v_item, v_value, v_token, parts, out)
#define FROM_SOURCE(SPACE)                                                                                     \
  SPACE::reshape_and_cache_kernel<__hip_bfloat16, __hip_bfloat16, Fp8KVCacheDataType::kAuto><<<n, items>>>(  \
      (__hip_bfloat16*)key, (__hip_bfloat16*)value, (__hip_bfloat16*)kc, (__hip_bfloat16*)vc, (int64_t*)slots,  \
      heads * head, heads * head, heads, head, block, 8, nullptr, nullptr, false)
  switch (kind) {
    case SOURCE: FROM_SOURCE(vllm); break;
    case KNOWN: FROM_SOURCE(known); break;
    case COPY: GO(COPY, n, items); break;
    case K_ONLY: GO(K_ONLY, n, items); break;
    case V_VECTOR: GO(V_VECTOR, n, items); break;
    case V_WORD: GO(V_WORD, n, items); break;
    case WHERE: GO(WHERE, n, items); break;
    case SPLIT: GO(SPLIT, n * parts, 64); break;
    case EMPTY: empty<<<n, items>>>(); break;
    case SLED: sled<<<1280, 64>>>(n, out); break;
  }
  return hipGetLastError();
}
